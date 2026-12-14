+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "移动机器人"
skill_id = "mobile-robots"
level = "进阶"
status = "planned"
date = "2026-12-14"
updated = "2026-12-14"
updated_at = "2026-12-14 00:15"
version = 17
description = "移动机器人：差速/阿克曼/全向底盘运动学、四足步态与 WBC、人形 ZMP/MPC、自主导航分层架构，含运动学推导、对比表、代码与面试追问链。"
math = true
+++

# 移动机器人

> **等级**：进阶 ｜ **子领域**：动作空间与控制 ｜ **技能 ID**：`mobile-robots`

## 技能概述

移动机器人按底盘形态分为轮式（差速/阿克曼/全向）和足式（四足/双足人形）。轮式底盘运动学简单、效率高，适合平坦环境；足式能跨越复杂地形但控制难度大。自主导航则是把"从 A 到 B"拆解成定位→全局规划→局部避障→控制的**分层架构**。本技能把这些本体形态的建模与控制放在一个框架下对比。

```mermaid
flowchart TD
    A[底盘形态] --> B[轮式: 差速/阿克曼/全向]
    A --> C[足式: 四足/双足]
    B --> D[运动学模型 → 速度指令]
    C --> E[步态/平衡控制: WBC/ZMP/MPC]
    D & E --> F[自主导航分层]
    F --> G[定位 → 全局规划 → 局部避障 → 控制]
```

## 轮式底盘运动学

| 底盘 | 自由度 | 运动学特点 | 场景 |
|---|---|---|---|
| 差速（两轮） | 2（v, ω） | $v_L,v_R$ 决定线速度/角速度，$v=(v_L+v_R)/2,\ \omega=(v_R-v_L)/L$ | 室内 AGV、原地转向 |
| 阿克曼（汽车） | 2（v, δ） | 前轮转向、最小转弯半径约束，非完整 | 室外车辆、自动驾驶 |
| 全向（麦轮） | 3（vx, vy, ω） | 轮子 45° 布置，可横向平移 | 狭窄空间、灵活对接 |

非完整约束（阿克曼/差速不能横向平移）是路径规划要考虑的核心限制。

## 足式控制要点

- **四足**：步态（Trot/Walk/Gallop）+ 全身控制（WBC），用 QP 分配接触力，MPC 预测质心轨迹（详见 `quadruped-rl`、`mpc`）。
- **双足人形**：ZMP/ Capture Point 判平衡，MPC 生成步态，全身协调上下半身（详见 `zmp`、`humanoid-wholebody`）。
- 足式的关键难点：接触切换的非光滑动力学、实时性要求高、Sim2Real gap。

## 自主导航分层架构

1. **定位**：AMCL / SLAM / GNSS+IMU 融合，给出机器人在地图中的位置。
2. **全局规划**：A*/Dijkstra 在拓扑或栅格地图上找全局路径。
3. **局部规划/避障**：TEB/DWA/动态窗口法，结合实时障碍物生成局部轨迹。
4. **控制**：跟踪局部轨迹，输出底盘速度或关节力矩。

层与层之间通过频率分层解耦：规划低频（事件级）、控制高频（见 `rt-loop`）。

## 代码：差速底盘运动学逆解

```python
import math
def diff_drive_inverse(v, omega, wheel_base=0.5, wheel_radius=0.1):
    """由期望线速度v、角速度omega求左右轮速"""
    v_l = (v - omega * wheel_base / 2) / wheel_radius
    v_r = (v + omega * wheel_base / 2) / wheel_radius
    return v_l, v_r   # rad/s

# 圆弧运动：给定转弯半径R，omega = v / R
v_l, v_r = diff_drive_inverse(v=0.5, omega=0.5/2.0)
print(f'左轮 {v_l:.2f} rad/s, 右轮 {v_r:.2f} rad/s')
```

## 面试追问链

- **Q：差速和阿克曼底盘的核心区别？** → 差速靠左右轮速差转向、可原地旋转；阿克曼靠前轮转角、受最小转弯半径约束、不能原地转向。
- **Q：什么是非完整约束？** → 约束速度而非位置的约束（如车不能横移）；影响可达位形与路径规划方式。
- **Q：为什么导航要分层？** → 全局规划保证最优路径但慢，局部避障快但短视；分层兼顾全局最优与实时避障。
- **Q：轮式和足式怎么选？** → 平坦高效场景选轮式；复杂地形、台阶、越障选足式，代价是控制复杂度和能耗。
- **Q：WBC 在足式机器人里做什么？** → 把高层任务（质心轨迹、末端位姿）和平衡/接触约束一起用优化（QP）分配到全身关节力矩。

<!-- course-full-migration:phyai:18-移动机器人运动规划新版-022bd76a -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 18-移动机器人运动规划新版 · L1-V3

Motion Planning for
Mobile Robots
Ph.D. in Robotics
Hong Kong University of Science and Technology
Assistant Professor,Zhejiang University
Fei Gao主讲人

Outline
2. Course Outline
3. Typical Planning Methods Overview
4. Map Representation
5. Pre-requirement
1. Introduction
6. Homework
2

Introduction
3

• This course is about:
• Academism (old school) planning pipeline
• Path finding algorithm
• Trajectory generation/optimization
• Real-time software implementation
• This course is NOT about:
• Dynamics Modelling 
• Robot design 
• End-to-end navigation 
• Learning-based method 
• Mathematical/theoretical proof 
• This course may also cover:
• Autonomy for mobile robots
• Paper recommendations
• Cutting-edge research direction/ethics
4
About this Course

Basic Expectation
• Discipline:
• Every researcher has his own taste/style. Since you choose this course, please follow my style.
• Q&A only at appointed office time.
• Finish your homework by yourself.
• Project:
• Basic algorithm validation (MATLAB)
• Sophisticated engineering implementation (ROS/C++)
5
每位研究者都有自己的风格和品味,如果你们选择了这门课,那请你们在这门课的范围内,尽量
follow我们的风格。我相信,如果大家跟随老师的风格,无论如何,大家最后都会收获很多很多。
我简单说一下我的风格:我的风格一定是实用第一,任何算法如果没有很好的实用价值,那我就认为
它在实际的机器人系统上没有太大实际意义。我教给大家的算法,希望不要仅停留在Matlab的数值验
证层面,更要在C++或者ROS里面跑起来,在嵌入式系统中跑起来。这就是我的风格!

Teaching Team
Instructor 1: Fei Gao
Assistant Professor, ZJU
Ph.D, HKUST
Email: fgaoaa@connect.ust.hk
6
Instructor 2: Chaoqun Wang
Research Professor, SDU
Ph.D, CUHK
Email: zychaoqun@gmail.com
Instructor 3: Shupeng Lai
Adjunct Assistant Professor, NUS
Ph.D, NUS
Email: shupenglai@gmail.com
Instructor 4: Delong Zhu
Research Engineer, Huawei ADS
Ph.D, CUHK
Email: dlzhu@ee.cuhk.edu.hk

• Lecture time:
• Every Friday night 19:00
• Course Community:
• www.shenlanxueyuan.com/course/315/threads/show
• Course Website:
• www.shenlanxueyuan.com/course/315
• Course Wechat Group:
• Connect the class teacher
7
Information

Workload
• Expected Student Background:
• Linear algebra
• Probability
• MATLAB programming skills
• C++ programming skills (VERY IMPORTANT)
• Linux
• Love robots 
• Workload:
• Attend lectures
• Lots of project work
• Have fun with robots 
8

• Perception-Planning-Control action loop
ControlSensing
Localization
Planning
Mapping
What is autonomous robot
Definition: an autonomous robot is a robot that performs behaviors or tasks with a high degree
of autonomy (without external influence).
9
Subjects: Computer Science, Automation, Mechanism, Electronics ...

Autonomous robot: applications
10

• Estimation
• Low latency
• High accuracy & consistency
• Perception
• 3D sensing & dense perception
• Map fusion & integration for planning
• Planning
• Complex & unknown environments
• Safety & dynamical feasibility
• Limited sensing & computation
• Control
• Aggressive maneuvers
• Smooth trajectory tracking
What is autonomous robot

• Basic requirements
 Safety: collision avoidance
 Smoothness: energy saving, comfort
 Kinodynamic feasibility: executable, controllable
• Old-school pipeline
 Front-end path finding
 Search for an initial safe path
 Low dimensional
 Discrete space
 Back-end trajectory generation
 Search for an executable trajectory
 High dimensional
 Continuous space
What is motion planning
12

How to do robotics research
• Find a problem
 A problem only in your imagination is not a problem at all.
 A robotician must be an engineer first.
 Hot topic is just hot.
 Be honest.
• Solve a problem
 Don’t intentionally making things complicated.
 Simple but effective solution is always preferable.
 Simulation tells nothing, show everyone real robots.
 Solve real problems.
 Solve it 100%, or not.
13

How to do motion planning
• Overall knowledge of planning
 Choose suitable methods for different scenarios.
 Design customized strategy.
• Dirty hands
 Don’t wait, don’t just read papers. Do it yourself.
 A lot of coding work.
 A lot of field work.
• Know the whole system well
 Take care every component in your robot.
14

Groups and Researchers
15
University of Pennsylvania
 GRASP Lab,Vijay Kumar
Research Interests: planning, control, swarm
Homepage: www.kumarrobotics.org
Massachusetts Institute of Technology
 Jonathan How
Research Interests: modelling, control, planning
Homepage: www.mit.edu/~jhow
 Nicholas Roy
Research Interests: perception, learning
Homepage: groups.csail.mit.edu/rrg
Carnegie Mellon University
 Nathan Michael
Homepage: www.rislab.org
 Sebastian Scherer
Research Interests: perception, planning
Homepage: theairlab.org
University of California, Berkeley
 Markus Mueller
Research Interests: control, planning
ETH Zurich
 ASL Team, Roland Siegwart
Research Interests: perception, control
Homepage: asl.ethz.ch
 Raffaello D’Andrea
Research Interests : control, swarm
Homepage: raffaello.name
University of Zurich
 Davide Scaramuzza
Research Interests : perception, control
Homepage: rpg.ifi.uzh.ch
Hong Kong University of Science Technology
 Shaojie Shen
Research Interests : UAV
Homepage: uav.ust.hk
 Ming Liu
Research Interests : UGV
Homepage: ram-lab.com

Helen Oleynikova
helenol.github.io
Graduate at Jan. 2019, from ASL team, ETH
Supervised by Roland Siegwart
Author of VoxBlox
Planning and mapping
Young researchers who most related to me
Sikang Liu
github.com/sikang
Graduate at Aug. 2018, from GRASP Lab,UPenn
Supervised by Vijay Kumar
Planning
16

Course Outline
17

 SEARCH-BASED PATH FINDING
 Graph Search Basis
 Dijkstra and A*
 Jump Point Search
 Homework
 SAMPLING-BASED PATH FINDING
 Probabilistic Road Map
 Rapidly-exploring Random Tree (RRT)
 Optimal Sampling-based Methods
 Advanced Sampling-based Methods
 Homework
 KINODYNAMIC PATH FINDING
 Introduction
 State-state Boundary Value Optimal Control Problem
 State Lattice Search
 Kinodynamic RRT*
 Hybrid A*
 Homework
Front-end: Path finding
18

 MINIMUM SNAP TRAJECTORY GENERATION
 Differential Flatness
 Minimum Snap Optimization
 Closed-form Solution to Minimum Snap
 Time Allocation
 Implementation in Practice
 Homework
 SOFT AND HARD CONSTRAINED TRAJECTORY OPTIMIZATION
 Soft Constrained Trajectory Optimization
 Hard Constrained Trajectory Optimization
 Homework
Back-end: Trajectory Generation
19

 MARKOV DECISION PROCESS-BASED PLANNING
 Uncertainties in Planning and MDP
 Minimax Cost Planning and Expected Cost Minimal Planning
 Value Iteration and Real-Time Dynamic Programming
 Homework
 MODEL PREDICTIVE CONTROL FOR ROBOTICS PLANNING
 Introduction
 Linear MPC
 Non-linear MPC
 Homework
MDP & MPC
20

Overview
21

• Sampling-based methods
• Probabilistic roadmap (PRM)
• Rapidly exploring random tree (RRT)
• RRT*, informed RRT*
• Search-based methods
• General graph search: DFS, BFS
• Dijkstra and A* search
• Jump point search
22
A* search example
RRT example
Front-end: Path Finding

Probabilistic Roadmap (PRM)
qstart
qgoal
C-space
23
Sampling-based Method

RRT* vs RRT
24
Sampling-based Method

Informed RRT*
Sampling-based Method
25

Search-based Method
• For every search problem, there’s a corresponding
state space graph
• Connectivity between nodes in the graph is
represented by (directed or undirected) edges
26
Grid-based graph: use grid as vertices and grid connections as edges The graph generated by probabilistic roadmap (PRM)

Dijkstra’s vs. A*
• Dijkstra’s algorithm expanded in all directions
• A* expands mainly towards the goal, but does not hedge its bets to ensure optimality
27
Search-based Method

28
A* vs. JPS
Search-based Method

29
Kinodynamic Path Finding
State Lattice Search

30
Kinodynamic Path Finding
Hybrid A*
Discrete control
1.Follow A* algorithm
2. Forward simulate states with different
discrete control inputs
3. Keep only 1 state in each grid

31
Kinodynamic Path Finding
Hybrid A*

32
Kinodynamic Path Finding
Kinodynamic RRT*
Initial State
Final State
1.Follow RRT* algorithm
2.Sample a random state
3. Solve two state boundary optimal control
problem
Discrete state

33
Kinodynamic Path Finding
Kinodynamic RRT*

34
Back-end: Trajectory Optimization
Basic Minimum-snap

35
Basic Minimum-snap
Back-end: Trajectory Optimization

Hard constrained Minimum-snap
36
Back-end: Trajectory Optimization

Back-end: Trajectory Optimization
Hard constrained Minimum-snap
37

Soft constrained Minimum-snap
38
Back-end: Trajectory Optimization

Back-end: Trajectory Optimization
Soft constrained Minimum-snap
39

Map Representation
40

Map
Data Structure Fusion Method
41

Occupancy grid map
• Most Dense
• Structural
• Direct Index Query
https://github.com/ANYbotics/grid_map
42

Octo-map
• Sparse
• Structural
• Indirect Index Query
https://octomap.github.io/
43

Voxel hashing
• Most Sparse
• Structural
• Indirect Index Query
https://github.com/niessner/VoxelHashing http://www.robots.ox.ac.uk/~victor/infinitam/
Voxel Hashing: InfiniTAM:
44

Point cloud map
• Un-ordered
• No Index Query
http://pointclouds.org/
PCL
45

TSDF map
https://github.com/personalrobotics/OpenChisel
Truncated Signed Distance Functions
OpenChisel
46

ESDF map
FIESTAVoxBlox TRR’s Local Map
https://github.com/ethz-asl/voxblox https://github.com/HKUST-Aerial-
Robotics/Teach-Repeat-Replan
https://github.com/HKUST-Aerial-
Robotics/FIESTA
Euclidean Signed Distance Functions
Incremental Update, Global Map Batch Update, Local Map
Distance Transforms of Sampled Functions, PF Felzenszwalb

More ?
Free-space Roadmap
https://github.com/HKUST-Aerial-Robotics/Teach-Repeat-Replan
48

Voronoi Diagram Map
https://github.com/ethz-asl/mav_voxblox_planning 49
More ?

Pre-requirement
50

Linux
• Linux file system
• How to install software in linux
• Useful commands
51

C++ and GCC  Toolchain
• C with class ?
• Gcc, Makefile, CMakeList
• Write CMakeList
• How to solve problems: google and document
52

ROS
• Follow ROS tutorial
• Ubuntu 16.04 + ros kinetic is recommended
53

Matlab
• Please install Matlab
54

Homework
55

Thanks for Listening

<!-- course-full-migration:phyai:18-移动机器人运动规划新版-e3c48e6c -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 18-移动机器人运动规划新版 · motionplanningL2

Ph.D. in Robotics
Hong Kong University of Science and Technology
Assistant Professor,Zhejiang University
Fei Gao主讲人
SEARCH-BASED PATH
FINDING
Lecture 2

Outline
2
2. Dijkstra and A*
3. Jump Point Search
4. Homework
1. Graph Search Basis

Graph Search Basis
3

Configuration Space
4

Configuration Space
• Robot configuration: a specification of the positions of all points of the robot
• Robot degree of freedom (DOF): The minimum number n of real-valued coordinates
needed to represent the robot configuration
• Robot configuration space: a n-dim space containing all possible robot configurations,
denoted as C-space
• Each robot pose is a point in the C-space
5

(1) Rectangular mobile robot
(2) Circular mobile robot
Check collision for the robot geometry
Configuration Space Obstacle
• Planning in workspace
• Robot has different shape and size
• Collision detection requires knowing the robot geometry - time consuming and hard
6

Robot becomes a point
Configuration Space Obstacle
• Planning in configuration space
• Robot is represented by a point in C-space, e.g. position (a point in R 3), pose (a point in SO(3)),etc.
• Obstacles need to be represented in configuration space (one-time work prior to motion planning),
called configuration space obstacle, or C-obstacle
• C-space = (C-obstacle) ∪ (C-free)
• The path planning is finding a path between start point qstart and goal point qgoal within C-free
7

Workspace and Configuration Space Obstacle
If we model the robot conservatively as
a ball with radius δ_r,
then the C-space can be constructed by
inflating obstacle at all directions by δ_r.
• In workspace
• Robot has shape and size (i.e. hard for motion planning)
• In configuration space: C-space
• Robot is a point (i.e. easy for motion planning)
• Obstacle are represented in C-space prior to motion planning
• Representing an obstacle in C-space can be extremely complicated. So approximated
(but more conservative) representations are used in practice.
8

Graph and Search Method
9

Search-based Method
G A B
D C
F
E
G A B
D C
F
E
G A B
D C
F
E
Undirected
Directed
G A B
D C
F
E
Weighted
4 6 2
1 1
5
1 7
Graphs
Graphs have nodes and edges
10

Search-based Method
• State space graph: a mathematical representation of
a search algorithm
• For every search problem, there’s a corresponding state space graph
• Connectivity between nodes in the graph is represented by (directed or undirected) edges
Grid-based graph: use grid as vertices and grid connections as edges The graph generated by probabilistic roadmap (PRM)
11

Graph Search Overview
• The search always start from start state XS
• Searching the graph produces a search tree
• Back-tracing a node in the search tree gives us a path from the start state to that node
• For many problems we can never actually build the whole tree, too large or inefficient – we only want to reach the goal node asap.
12

Graph Search Overview
• Maintain a container to store all the nodes to be visited
• The container is initialized with the start state XS
• Loop
• Remove a node from the container according to some pre-defined score function
• Visit a node
• Expansion: Obtain all neighbors of the node
• Discover all its neighbors
• Push them (neighbors) into the container
• End Loop
13

Graph Search Overview
• Question 1: When to end the loop?
• Possible option: End the loop when the container is empty
• Question 2: What if the graph is cyclic?
• When a node is removed from the container (expanded / visited), it should never be added back
to the container again
• Question 3: In what way to remove the right node such that
the goal state can be reached as soon as possible, which
results in less expansion of the graph node.
14

Graph Traversal
BFS uses “first in first out” DFS uses “last in first out”
Enqueue
Dequeue
Back Front
This is a queue
Push Pop
Back
Front
This is a stack
• Breadth First Search (BFS) vs. Depth First Search (DFS)
15

• Strategy: remove / expand the deepest node in the container
Depth First Search (DFS)
16

• Implementation: maintain a last in first out (LIFO) container (i.e. stack)
S
Init container
S
Remove node with the
largest tree level
S
d e p Expansion
p
e
d
d e p Add children of expended node into container
p
e
d Remove node with the largest tree level
Loop
Depth First Search (DFS)
17

Depth First Search (DFS)
Courtesy: Amit Patel's Introduction to A*, Stanford
18

• Strategy: remove / expand the shallowest node in the container
Breadth First Search (BFS)
19

• Implementation: maintain a first in first out (FIFO) container (i.e. queue)
Remove node with the
smallest tree level
SInit container
S Expansion
S
d e p Add children of expended node into container
p
e
d
d e p Remove node with the smallest tree level
p
e
d
Loop
Breadth First Search (BFS)
20

Breadth First Search (BFS)
Courtesy: Amit Patel's Introduction to A*, Stanford
21

BFS vs. DFS: which one is useful?
Remember BFS.

23
Heuristic search

Greedy Best First Search
• Euclidean Distance
• Manhattan Distance
Both are approximations for the actual shortest path.
• Definition: A heuristic is a guess of how close you are to the target.
• BFS and DFS pick the next node off the frontiers based on which was “first in” or “last in”.
• Greedy Best First picks the “best” node according to some rule, called a heuristic.
• A heuristic guides you in the right direction.
• A heuristic should be easy to compute.
24

Greedy Best First Search
Courtesy: Amit Patel's Introduction to A*, Stanford
Looks pretty good.
25

Greedy Best First Search
But with obstacles ...
26
Courtesy: Amit Patel's Introduction to A*, Stanford

Costs on Actions
• A practical search problem has a cost “C” from a node to its neighbor
• Length, time, energy, etc.
• When all weight are 1, BFS finds the optimal solution
• For general cases, how to find the least-cost path as soon as possible?
27

Dijkstra and A*
28

29
Algorithm Workflow

Dijkstra’s Algorithm
• Strategy: expand/visit the node with cheapest accumulated cost g(n)
• g(n): The current best estimates of the accumulated cost from the start state to node “n”
• Update the accumulated costs g(m) for all unexpanded neighbors “m” of node “n”
• A node that has been expanded/visited is guaranteed to have the smallest cost from the start state
30

• Maintain a priority queue to store all the nodes to be expanded
• The priority queue is initialized with the start state XS
• Assign g(XS)=0, and g(n)=infinite for all other nodes in the graph
• Loop
• If the queue is empty, return FALSE; break;
• Remove the node “n” with the lowest g(n) from the priority queue
• Mark node “n” as expanded
• If the node “n” is the goal state, return TRUE; break;
• For all unexpanded neighbors “m” of node “n”
• If g(m) = infinite
• g(m)= g(n) + Cnm
• Push node “m” into the queue
• If g(m) > g(n) + Cnm
• g(m)= g(n) + Cnm
• end
• End Loop
Dijkstra’s Algorithm
31

S0
Init. queue
Remove node with the
smallest g(n)
S 0 Expansion
S
d e p
0
3 9 1
3 9 1 Push neighbors of expanded nodes into the queue
p
d
e
d e p
3 9 1 1
3
9 Remove node with the smallest g(n)
p
e
d
3
9
1
32
Loop
Dijkstra’s Algorithm

Pros and Cons of Dijkstra’s Algorithm
• The good:
• Complete and optimal
• The bad:
• Can only see the cost accumulated so far (i.e. the uniform cost), thus exploring next state in every “direction”
• No information about goal location
33

Search Heuristics
• Recall the heuristic introduced in Greedy Best First Search
• Overcome the shortcomings of uniform cost search by inferring
the least cost to goal (i.e. goal cost)
• Designed for particular search problem
• Examples: Manhattan distance VS. Euclidean distance
34

A*: Dijkstra with a Heuristic
• Accumulated cost
• g(n): The current best estimates of the accumulated cost from the start state to node “n”
• Heuristic
• h(n): The estimated least cost from node n to goal state (i.e. goal cost)
• The least estimated cost from start state to goal state passing through node
“n” is f(n) = g(n) + h(n)
• Strategy: expand the node with cheapest f(n) = g(n) + h(n)
• Update the accumulated costs g(m) for all unexpanded neighbors “m” of node “n”
• A node that has been expanded is guaranteed to have the smallest cost from the start state
35

• Maintain a priority queue to store all the nodes to be expanded
• The heuristic function h(n) for all nodes are pre-defined
• The priority queue is initialized with the start state XS
• Assign g(XS)=0, and g(n)=infinite for all other nodes in the graph
• Loop
• If the queue is empty, return FALSE; break;
• Remove the node “n” with the lowest f(n)=g(n)+h(n) from the priority queue
• Mark node “n” as expanded
• If the node “n” is the goal state, return TRUE; break;
• For all unexpanded neighbors “m” of node “n”
• If g(m) = infinite
• g(m)= g(n) + Cnm
• Push node “m” into the queue
• If g(m) > g(n) + Cnm
• g(m)= g(n) + Cnm
• end
• End Loop
Only difference comparing to
Dijkstra’s algorithm
A* Algorithm
36

1st dequeue
& expand
S
a
g= 0
1
h=5
f=6
2nd dequeue
& expand
a
b d e
g=1
1 3 5
h=6 h=2 h=1
f=8 f=6 f=7 2nd enqueue
d
e
b
f=6
f=7
f=8 3rd dequeue
& expand
e
b
d
G
g=4
2
h=0
f=6
f=7
f=8 3rd enqueue
e
b
Gf=6
f=7
f=8 4th dequeue
e
b
G
f=7
f=8
Initial queue
Sf=6 1st enqueue
af=6
A* Example
37

A* Optimality
• What went wrong?
• For node A: actual least cost to goal (i.e. goal cost) < estimated
least cost to goal (i.e. heuristic)
• We need the estimate to be less than actual least cost to goal
(i.e. goal cost) for all nodes!
38

Admissible Heuristics
• A Heuristic h is admissible (optimistic) if:
• h(n) <= h*(n) for all node “n”, where h*(n) is the true least cost to goal from node “n”
• If the heuristic is admissible, the A* search is optimal
• Coming up with admissible heuristics is most of what’s involved in using A* in practice.
• Example:
39

Heuristic Design
An admissible heuristic function has to be designed case by case.
• Euclidean Distance
• Manhattan Distance
Is Euclidean distance (L2 norm) admissible?          Always
Is Manhattan distance (L1 norm) admissible?        Depends
Is L∞ norm distance admissible?                           Always
Is 0 distance admissible? Always
40

• Dijkstra’s algorithm expanded in all directions
• A* expands mainly towards the goal, but does not hedge its bets to
ensure optimality
Dijkstra’s VS A*
41

Sub-optimal Solution
Weighted A*:
What if we intend to use an over-estimate heuristic?
• Suboptimal path
• Faster
Expands states based on
f = g + εh, ε > 1 =bias towards states that
are closer to goal.
Shallow local minima
Weighted A*-> Anytime A*-> ARA*->D*
Beyond the scope of this course
42
• Weighted A* Search:
➢ Optimality vs. speed
➢ ε-suboptimal:
cost(solution) <= εcost (optimal solution)
➢ It can be orders of magnitude faster than A*

43
Greedy Best First Search vs. Weighted A* vs. A*
Animation from: http://qiao.github.io/PathFinding.js/visual/
Most Greedy Tunable Greediness Optimal
f = a ∙ g + b ∙ h
a = 0, b = 1 a = 1, b = 1a = 1, b = ε > 1
Dijkstra: a = 1, b = 0

44
Engineering Considerations

Example:Grid-based Path Search
How to represent grids as graphs?
Each cell is a node. Edges connect adjacent cells.
4 connection 8 connection
Common Choice!
45

Grid-based Path Search: Implementation
• Create a dense graph.
• Link the occupancy status stored in the grid map.
• Neighbors discovered by grid index.
• Perform A* search.
• Priority queue in C++
• std::priority_queue
• std::make_heap
• std::multimap
46

The Best Heuristic
They are useful, but none of them is the best
choice, why?
Because none of them is tight.
Euclidean Heuristic
Why so many nodes expanded?
Because Euclidean distance is far from the truly theoretical optimal
solution.
Tight means who close they measure the true shortest distance.
• Recall:
• Is Euclidean distance (L2 norm) admissible?
• Is Manhattan distance (L1 norm) admissible?
• Is L∞ norm distance admissible?
• Is 0 distance admissible?
47

The Best Heuristic
How to get the truly theoretical optimal solution?
Fortunately, the grid map is highly structural.
dx=abs(node.x −goal.x)
dy=abs(node.y −goal.y)
h=(dx+dy)+(√2−2)∗min(dx,dy)
Compare
• You don’t need to search the path.
• It has the closed-form solution!
For 3D case, we also have a similar
version of this.
Diagonal Heuristic
48

Tie Breaker
h = h × 1.0 + p
p < minimum cost of one step expected maximum path cost
Slightly breaks the
admissibility of h, does
it matter?
• Many paths have the same f value.
• No differences among them making them
explored by A* equally.
• Manipulate the f value breaks the tie.
• Make same f values differ.
• Interfere h slightly.
49

Tie Breaker
Core idea of tie breaker:
Find a preference among same cost paths
Better/other tie breaker?
• When nodes having same f, compare their h.
• Add deterministic random numbers to the heuristic or edge
costs (A hash of the coordinates).
• Prefer paths that are along the straight line from the starting
point to the goal.
• ... Many customized ways
dx1 = abs node. x − goal. x
dy1 = abs(node. y − goal. y)
dx2 = abs start. x − goal. x
dy2 = abs start. y − goal. y
cross = abs(dx1 × dy2 − dx2 × dy1)
h = h + cross × 0.001
50

Tie Breaker
• Prefer paths that are along the straight line from
the starting point to the goal.
Or a systematic approach: Jump Point Search (JPS)
Both optimal, but ...
Looks good
Looks wired
It’s the shortest path, but harm for trajectory
generation (smoothing).
51

Jump Point Search
52

53
Algorithm Workflow

Jump Point Search
Core idea of JPS:
Find symmetry and break them.
A* explore all symmetric path. JPS choose one path.
JPS explores intelligently, because it always looks ahead based on a rule.
Grey node: Added in the Open List.
54

Look Ahead Rule
1 2 3
4 x 5
6 7 8
1 2 3
4 x 5
6 7 8
1 2 3
4 x 5
6 7 8
1 2 3
4 x 5
6 7 8
Consider:
• current node x
• x’s expanded direction
Neighbor Pruning Forced Neighbors
straight diagonal
• Gray nodes: inferior neighbors, when going to them,
the path without x is cheaper. Discard.
• White nodes: natural neighbors.
• We only need to consider natural neighbors when
expand the search.
• There is obstacle adjacent to x
• Red nodes are forced neighbors.
• A cheaper path from x’s parent to them is blocked
by obstacle.
55
See: http://users.cecs.anu.edu.au/~dharabor/data/papers/harabor-grastien-aaai11.pdf Equation 1/2

Jumping Rules
p(x) x y
z
Jumping Straight
x
p(x) w
y z
Jumping Diagonally
• Recursively apply straight pruning rule and identify y as a jump point successor of x. This node is interesting
because it has a neighbor z that cannot be reached optimally except by a path that visits x then y.
• Recursively apply the diagonal pruning rule and identify y as a jump point successor of x.
• Before each diagonal step we first recurse straight. Only if both straight recursions fail to identify a jump point
do we step diagonally again.
• Node w, a forced neighbor of x, is expanded as normal. (also push into the open list, the priority queue)
56
1 2 3
4 x 5
6 7 8
1 2 3
4 x 5
6 7 8
1 2 3
4 x 5
6 7 8
1 2 3
4 x 5
6 7 8
Look Ahead Rule

Jump Point Search
• Expand horizontally and vertically.
• Both jumps end in obstacles.
• Move diagonally.
57

Jump Point Search
• Expand horizontally and vertically.
• Both jumps end in obstacles.
• Move diagonally.
58

Jump Point Search
• Expand horizontally and vertically.
• Both expansions end in obstacles.
• Move diagonally.
59

Jump Point Search
• Vertically expansion end in obstacle.
• Right-ward expansion finds a node with a
forced neighbor.
1 2 3
4 x 5
6 7 8
Recall the rule
1 2 3
4 x 5
6 7 8
So we have
• Remember: you can only jump straight or diagonally;
never piecewise jump

Jump Point Search
• Now this node is of interested.
• Put it to open list.
61

Jump Point Search
• Maintain a priority queue to store all the nodes to be expanded
• The heuristic function h(n) for all nodes are pre-defined
• The priority queue is initialized with the start state XS
• Assign g(XS)=0, and g(n)=infinite for all other nodes in the graph
• Loop
• If the queue is empty, return FALSE; break;
• Remove the node “n” with the lowest f(n)=g(n)+h(n) from the priority queue
• Mark node “n” as expanded
• If the node “n” is the goal state, return TRUE; break;
• For all unexpanded neighbors “m” of node “n”
• If g(m) = infinite
• g(m)= g(n) + Cnm
• Push node “m” into the queue
• If g(m) > g(n) + Cnm
• g(m)= g(n) + Cnm
• end
• End Loop
Recall A*’s pseudo-code, JPS’s is all the same!
A*: “Geometric” neighbors
JPS: “Jumping” neighbors
62

63
Example

Jumping Example
Planning Case
64

Jumping Example
65
• Expand—>move diagonally
• Find a critical node finally, add it into open list.
• Pop it(the only one) from the open list.
• Expand vertically, end at obstacles.

Jumping Example
66
• Expand horizontally, meets a node with a forced
neighbor.
• Add it to open list
1 2 3
4 x 5
6 7 8
1 2 3
4 x 5
6 7 8
Recall the rule So we have

Jumping Example
67
• Expand diagonally, expand, find nothing.
• Finish the expansion of the current node.

Jumping Example
68
• Examine the “new best” node in the open list.
• Expand horizontally.
• Finds nothing.
1 2 3
4 x 5
6 7 8
Remember the rule

Jumping Example
69
• Move diagonally.
• Expand along vertical and horizontal first.

Jumping Example
70
• Finds nothing.
• Move diagonally.

Jumping Example
71
• Expand horizontally and vertically.
• Finds the goal. Equally interested as finding a node
with a forced neighbor.
• Add this node to open list.
• Finish the expand of the current node (No naturally
neighbors left).
• Pop it out of the open list.

Jumping Example
72
• Examine the “new best” node in the open list.
• Expand horizontally (nowhere), and vertically (finds
the goal).
• The end.

Jumping Example
Final Path
73

Thanks:
https://zerowidth.com/2013/a-visual-explanation-of-jump-point-search.html
(1) (2)
74
Example

75
Extension

3D JPS
Planning Dynamically Feasible Trajectories for Quadrotors using Safe Flight Corridors in 3-D Complex Environments,
Sikang Liu, RAL 2017
https://github.com/KumarRobotics/jps3d 76

Thanks: http://qiao.github.io/PathFinding.js/visual/
JPS A*
Do more tests by yourself!
77
Is JPS always better?
Maze-like environments

Is JPS always better?
• Most time, especially in complex environments, JPS is better, but far away from “always”. Why?
• JPS reduces the number of nodes in Open List, but increases the number of status query.
• You can try JPS in Homework 2.
• JPS’s limitation: only applicable to uniform grid map. 78
Conclusion:
• This is a simple example saying “No.”
• This case may commonly occur in
robot navigation.
• Robot with limited FOV, but a global
map/large local map.

Homework
79

Testing Environment
Matlab
80
C++
Basic Advance

Assignment:Basic
81
• This project work will focus on path finding and obstacle avoidance in a 2D grid map.
• A 2D grid map is generated randomly every time the Project is run, which contains the
obstacles, start point and target point locations will be provided. You can also change
the probability of obstacles in the map in obstacle_map.m
• You need to implement a 2D A* path search method to plan an optimal path with safety
guarantee.

Assignment:Advance
82
• I highly suggest you implement Dijkstra/A* with C++/ROS.
• Complex 3d map can be generated randomly. The sparsity of obstacles in this map is
tunable.
• An implementation of JPS is also provided. Comparisons can be made between A* and
JPS in different map set-up.

Thanks for Listening

<!-- course-full-migration:phyai:18-移动机器人运动规划新版-0aec54fb -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 18-移动机器人运动规划新版 · L3

Sample-based
path finding
Lecture 3
Ph.D.
The Chinese University of Hong Kong
Email: zychaoqun@gmail.com
Chaoqun Wang主讲人
Postdoc Fellow

Sampling Based-Planners
l Do not attempt to explicitly construct the C-Space and its boundaries
l Simply need to know if a single robot configuration is in collision
l Exploits simple tests for collision with full knowledge of the space
l Collision detection is a separate module- can be tailored to the application
l As collision detection improves, so do these algorithms
l Different approaches for single-query and multi-query requests
Preliminaries
A
B
A
B

Notion of Completeness in Planning
l Complete Planner: always answers a path planning query correctly in bounded time
l Probabilistic Complete Planner: if a solution exists, planner will eventually find it, using
random sampling (e.g. Monte Carlo sampling)
l Resolution Complete Planner: same as above but based on a deterministic sampling (e.g
sampling on a fixed grid).
Preliminaries

1. Probabilistic Road Map
2. Rapidly-exploring Random Tree
3. Optimal sampling-based path planning methods
4. Advanced path planning methods
5. Implementation
Content

Probabilistic Road Map

What is PRM?
l A graph structure
l Divide planning into two phases:
· Learning phase:
· Query phase:
l Checking sampled configurations and
connections between samples for collision can
be done efficiently.
l A relatively small number of milestones and local
paths are sufficient to capture the connectivity of
the free space
l
Goal
Start
Probabilistic Road Map

Start
Goal
l Learning phase:
· Sample N points in C-space
· Delete points that are not collision-free
l Detect the c-space with random points
Probabilistic Road Map

Goal
Start
l Learning phase:
· Connect to nearest points and get collision-free segments.
· Delete segments that are not collision free.
Probabilistic Road Map

l Query phase:
· Search on the road map to find a path from the start to the
goal (using Dijkstra’s algorithm or the A* algorithm).
·  Road map is now similar with the grid map (or a simplified
grid map)
Goal
Start
Probabilistic Road Map

Learning phase[1] Query phase[2]
[1] https://en.wikipedia.org/wiki/Probabilistic_roadmap
[2] https://www.youtube.com/watch?v=8Dln3sS_p4Q
Probabilistic Road Map

Start
GoalPros and Cons
l Pros
·  Probabilistically complete
l Cons
·  Required to solve 2 point boundary value problem
·  Build graph over state space but no particular focus on
generating a path
·  Not efficient
Probabilistic Road Map

Start
GoalNote: towards improving efficiency
l Lazy collision-checking
·  Collision-checking process is time-consuming, especially in
complex  or high-dimensional environments.
·  Sample points and generate segments without considering
the collision (Lazy).
Probabilistic Road Map

Start
Goal
Lazy collision-checking
Sample points and generate segments without
considering the collision (Lazy).
Probabilistic Road Map

Start
Goal
Lazy collision-checking
Collision-checking if necessary:
Find a path on the road map generated without collision-
checking
Probabilistic Road Map

Start
Goal
Lazy collision-checking
Collision-checking if necessary:
Delete the corresponding edges and nodes if the path is
not collision free.
Probabilistic Road Map

Start
Goal
Lazy collision-checking
Collision-checking if necessary:
·  Delete the corresponding edges and nodes if the path is
not collision free.
· Restart path finding.
Probabilistic Road Map

Probabilistic Road Map
Note:
l Learning phase
l Query phase
l Lazy collision-checking

Rapidly-exploring Random Tree

·   Build up a tree through generating “next
states” in the tree by executing random  controls
Rapidly-exploring Random Trees

Rapidly-exploring Random Trees

Rapidly-exploring Random Trees

Rapidly-exploring Random Trees

Rapidly-exploring Random Trees

Rapidly-exploring Random Trees

Rapidly-exploring Random Trees

Demonstration of RRT[1]
[1] https://www.youtube.com/watch?v=pOFtvZ_qVsA
Rapidly-exploring Random Trees

Rapidly-exploring Random Trees
l Pros:
·  Aims to find a path from the start to the goal
·  More target-oriented than PRM
l Cons:
· Not optimal solution
·  Not efficient(leave room for improvement)
· Sample in the whole space

Note: towards improving efficiency
Kd-tree
Rapidly-exploring Random Trees
(4.2,1.5)
0 1 2 3 4 5 6 7 8
1
2
3
4
5
6
7
8
(3.2,2.0)
(1.9,2.2)
(5.7,3.2)
(1.7,4.2) (2.9,4.3)
(3.1,6.5)
(4.0,4.7)
(4.5,6.4)
(5.5,4.6)
(6.7,4.3)
(6.9,6.9)
(4.2,1.5)
0 1 2 3 4 5 6 7 8
1
2
3
4
5
6
7
8
(3.2,2.0)
(1.9,2.2)
(5.7,3.2)
(1.7,4.2) (2.9,4.3)
(3.1,6.5)
(4.0,4.7)
(4.5,6.4)
(5.5,4.6)
(6.7,4.3)
(6.9,6.9)

Note: towards path planning efficiency
• Kd-tree
Rapidly-exploring Random Trees
(4.2,1.5)
0 1 2 3 4 5 6 7 8
1
2
3
4
5
6
7
8
(3.2,2.0)
(1.9,2.2)
(5.7,3.2)
(1.7,4.2) (2.9,4.3)
(3.1,6.5)
(4.0,4.7)
(4.5,6.4)
(5.5,4.6)
(6.7,4.3)
(6.9,6.9)
(4.0,
4.7)
(1.9,
2.2)
(6.7,
4.3)
(1.0,
0.5)
(2.9,
4.3)
(4.2,1.
5)
(5.5,
4.6)
(3.2,
2.0)
(1.7,
4.2)
(3.1,
6.5)
(5.7,
3.2)
(4.5,
6.4)
(6.9,
6.9)
• Other variants: Spatial grid, hill climbing,etc
• 参考:https://blog.csdn.net/junshen1314/article/details/51121582

Note: towards improving efficiency
Rapidly-exploring Random Trees
Bidirectional RRT / RRT Connect
• Grow a tree from both the start point
and the goal point
• Path finding when two trees are connected

Note: towards improving efficiency
Rapidly-exploring Random Trees
Bidirectional RRT / RRT Connect

Note: towards path planning efficiency
Rapidly-exploring Random Trees
Bidirectional RRT / RRT Connect

Rapidly-exploring Random Trees
l Incrementally build
l Rapidly searching
l Key functions: Sampling, Nearest, Collision-checking

Optimal sampling-based path
planning methods

Optimal sampling-based path planning methods
Rapidly-exploring Random Tree*

Optimal sampling-based path planning methods
Rapidly-exploring Random Tree*

Optimal sampling-based path planning methods
Rapidly-exploring Random Tree*

Optimal sampling-based path planning methods
Rapidly-exploring Random Tree*

Optimal sampling-based path planning methods
Rapidly-exploring Random Tree*

Optimal sampling-based path planning methods
Rapidly-exploring Random Tree*

Optimal sampling-based path planning methods
Rapidly-exploring Random Tree*
https://www.youtube.com/watch?v=YKiQTJpPFkA

Optimal sampling-based path planning methods
Kinodynamic-RRT*
Kinodynamic RRT*: Optimal Motion Planning for Systems with Linear Differential Constraints
Change Steer() function to fit with
motion or other constraints in robot
navigation.

Optimal sampling-based path planning methods
Kinodynamic-RRT*
Change Steer() function to fit with
motion or other constraints in robot
navigation.
1
2
3
4

Optimal sampling-based path planning methods
Kinodynamic-RRT*
[1] https://www.youtube.com/watch?v=RB3g_GP0-dU
Change Steer() function to fit with
motion or other constraints in robot
navigation.

Optimal sampling-based path planning methods
Anytime-RRT*
Anytime Motion Planning using the RRT∗
Keep optimizing the leaf RRT tree when the robot
executes the current trajectory Anytime Fashion

Optimal sampling-based path planning methods
• Rewire function
• RRT*
• Kino-dynamic RRT*
• Anytime RRT*

Advanced Sampling-based Methods

Advanced Sampling-based Methods
Informed RRT*
Informed RRT*: Optimal sampling-based path planning focused via direct sampling of an admissible ellipsoidal heuristic

Advanced Sampling-based Methods
Informed RRT*

Advanced Sampling-based Methods
Cross-entropy motion planning
Cross-entropy motion planning

Advanced Sampling-based Methods
Cross-entropy motion planning
......
Select elite paths Update sample region
Next sample round

Advanced Sampling-based Methods
Cross-entropy motion planning
Link of implementation on github:

Advanced Sampling-based Methods
Other variants
[1] An Overview of the Class of Rapidly-Exploring Random Trees
[2] http://msl.cs.uiuc.edu/rrt/
[a] https://arxiv.org/pdf/1308.0189.pdf
[b] http://pracsyslab.org/sst_software
[c] http://homepages.laas.fr/jcortes/Papers/jaillet_aaaiWS08.pdf
[d] https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=6606360
[e] https://robotics.cs.unc.edu/publications/Ichnowski2012_IROS.pdf
[f] https://github.com/zychaoqun
• Lower Bound Tree RRT (LBTRRT)[a]
• Sparse Stable RRT[b]
• Transition-based RRT (T-RRT)[c]
• Vector Field RRT[d]
• Parallel RRT (pRRT)[e]
• Etc.[f]

Implementation

Implementation
[1] https://ompl.kavrakilab.org/
[2] https://moveit.ros.org/
[3] https://industrial-training-master.readthedocs.io/en/melodic/_source/session4/Motion-Planning-CPP.html
• Open Motion Planning Library [1]
• Moveit with ROS [2]
• Tutorials[3]

Implementation
• Navigation stick - ROS
http://wiki.ros.org/move_base

Implementation
• Navigation stick - ROS
l Global planner
A*,D*, RRTs,etc
l Local planner
Dwa,eband, Teb,etc
[1] https://youtu.be/FsZ9b6fsQUg
Video demonstration of RRT implemented on ROS [1]

Homework
l Implementation of RRT
·  You can either use MATLAB or C++
·  Hints: write RRT as a global planner in ROS
• Bonus: Implementation of Informed-RRT*

?Q&A
在线问答

感谢各位聆听
T h a n k s  f o r  L i s t e n i n g!
结语

<!-- course-full-migration:phyai:18-移动机器人运动规划新版-b4f032de -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 18-移动机器人运动规划新版 · L4

Ph.D. in Robotics
Hong Kong University of Science and Technology
Assistant Professor,Zhejiang University
Fei Gao主讲人
KINODYNAMIC PATH
FINDING
Lecture 4

Outline
2
2. State Lattice Planning
3. Kinodynamic RRT*
1. Introduction
4. Hybrid A*
5. Homework

Introduction
3

What is kinodynamic
Kinodynamic : Kinematic + Dynamic
The kinodynamic planning problem is to synthesize a robot motion subject to simultaneous kinematic
constraints, such as avoiding obstacles, and dynamics constraints, such as modulus bounds on velocity,
acceleration, and force. A kinodynamic solution is a mapping from time to generalized forces or accelerations.
—— Kinodynamic Motion Planning, Bruce Donald, Patrick Xavier, John Canny, John Reif
• Differentially constrained
• Up to force (acceleration)
4

Why kinodynamic planning ?
Straight-line connections between pairs of states are typically not
valid trajectories due to the system’s differential constraints.
Ask: We have the back-end optimization, why
kinodynamic planning?
Recall the old-school pipeline: Path Finding Trajectory Optimization Mission Plan
5

Why kinodynamic planning ?
• Coarse-to-fine process
• Trajectory only optimizes locally
• Infeasible path means nothing to nonholonomic system
6

Examples
Unicycle and differential drive models:
ሶx
ሶy
ሶθ
=
cosθ
sinθ
0
∙ v +
0
0
1
∙ ω
Unicycle
v ≤ vmax
ω ≤ ωmax
(x, y)
ሶx
ሶy
ሶθ
=
r
2r
2
(ul+ur)cosθ
(ul +ur)sinθ
r (ur − ul) L
Differential drive
ul
ur
≤ ul,max
≤ ur,max
(x, y)
θ θ
v = r 2 (ul + ur)                ω = r L (ur − ul)
r
http://planning.cs.uiuc.edu/node659.html 7

Examples
ሶx
ሶy
ሶθ
=
vcosθ
vsinθ
r
L tan∅
Simplified car model
http://planning.cs.uiuc.edu/node658.html
(x, y)
θ
L
∅
v ≤ vmax, ∅ ≤ ∅max < π 2
v ∈ −vmax, vmax , ∅ ≤ ∅max < π 2
v = vmax, ∅ ≤ ∅max < π 2
Simple car model
Reeds & Shepp’s car
Dubin’s car
8

State Lattice Planning
9

Workflow
10

Basic idea
• Recall the search-based path finding method in L2
• For planning, how to build a graph?
• Is this graph doable for our real robot?
• Maintain a priority queue to store all the nodes to be expanded
• The heuristic function h(n) for all nodes are pre-defined
• The priority queue is initialized with the start state XS
• Assign g(XS)=0, and g(n)=infinite for all other nodes in the graph
• Loop
• If the queue is empty, return FALSE; break;
• Remove the node “n” with the lowest f(n)=g(n)+h(n) from the priority queue
• Mark node “n” as expanded
• If the node “n” is the goal state, return TRUE; break;
• For all unexpanded neighbors “m” of node “n”
• If g(m) = infinite
• g(m)= g(n) + Cnm
• Push node “m” into the queue
• If g(m) > g(n) + Cnm
• g(m)= g(n) + Cnm
• end
• End Loop
Search graph
Search tree

Basic idea
• We have many weapons to attack graph search.
• Assume the robot a mass point is not satisfactory any more.
• We now require a graph with feasible motion connections.
• We manually create (build) a graph with all edges
executable by the robot.
• This is the basic motivation for all kinodyanmic planning.
• State lattice planning is the most straight-forward one.
Forward direction:
discrete (sample) in
control space
Reverse direction:
discrete (sample) in
state space
12

Connection with previous lectures
• We manually create (build) a graph with all edges
executable by the robot.
Forward direction:
discrete (sample) in
control space
Reverse direction:
discrete (sample) in
state space
• Actually, this is a discretization
of control space!
• We assume the robot can move
in 4/8 directions
4 connection 8 connection
Things in L2
13

Connection with previous lectures
• We manually create (build) a graph with all edges
executable by the robot.
Forward direction:
discrete (sample) in
control space
Reverse direction:
discrete (sample) in
state space
• Actually, this is a discretization
of state space!
• Here the state is R2, only
position (x, y) is considered here.
Start
Goal
Things in L3
14

Build the graph, sample in control vs. state space
For a robot model: ሶs = f(s, u)
• The robot is differentially driven.
• We have an initial state s0 of the robot.
• Generate feasible local motions by:
 Select a u, fix a time duration T, forward simulate the system (numerical integration).
 Select a sf, find the connection (a trajectory) between s0 and sf.
u0 u1
u2s0
sf 0 sf 1
sf 2
xf
x0
• Forward simulation
• Fixed u, T
• No mission guidance,
• East to implement
• low planning efficiency
• Backward calculation
• Need calculate u, T
• Good mission guidance
• Hard to implement
• High planning efficiency 15

Sample in control space
Discretize acceleration
• Several-order integrator
• A nilpotent
• Very special, remember it
v0 =
1
0
0
Discretize jerk
v0 =
1
0
0
, a0 =
0
1
0System equation: ሶs = A ∙ s + B ∙ u
State: s =
x
y
z
ሶx
ሶy
ሶz
Input: u =
ሷx
ሷy
ሷz
0 0 0 1 0 0
0 0 0 0 1 0
0 0 0 0 0 1
000000
000000
000000
A



=




000
000
000
1 0 0
0 1 0
0 0 1
B



=




ሶs = A ∙ s + B ∙ u
3
3
3
0 0 0
0 0 0
00
0 0 0
I
I
A
I



=



3
0
0
0
B
I



=



Search-based Motion Planning for Quadrotors using Linear Quadratic Minimum Time Control,Sikang Liu, Nikolay Atanasov, Kartik Mohta, and Vijay Kumar
16

Sample in control space
System equation: ሶs = A ∙ s + B ∙ u
State: s =
x
y
z
ሶx
ሶy
ሶz
Input: u =
ሷx
ሷy
ሷz
ሶs = A ∙ s + B ∙ u
3
3
3
0 0 0
0 0 0
00
0 0 0
I
I
A
I



=



3
0
0
0
B
I



=



Search-based Motion Planning for Quadrotors using Linear Quadratic Minimum Time Control,Sikang Liu, Nikolay Atanasov, Kartik Mohta, and Vijay Kumar
()
0 0 ()
tAt A t
ms t e s e Bd u −=+
()Ft
()Gt
Ate
: state transition matrix,
critical to the integration.
If matrix A ∈ Rn×n is nilpotent, i.e. An = 0,    e At has a closed-form
expression in the form of an (n − 1) degree matrix polynomial in t.
23( ) ( ) ( )
1! 2! 3! !
k
At At At At AteI k= + + + + + +
17

Sample in control space
The lattice graph obtained by searching
9 discretization 25 discretization
Note
• During searching, the graph can
be built when necessary.
• Create nodes (state) and edges
(motion primitive) when nodes
are newly discovered.
• Save computational time/space.

Sample in control space
System equation:
ሶx
ሶy
ሶθ
=
v ∙ cosθ
v ∙ sinθ
r
L ∙ tan∅
State: s =
x
y
θ
Input: u = v ∅
• For every s ∈ T from the search tree
• Pick a control vector u
• Integrate the equation over short duration
• Add collision-free motions to the search tree
19
1) Select a s ∈ T
2) Pick v, ∅ and τ
3) Integrate motion from s
4) Add result if collision-free

Sample in state space
Generating Near Minimal Spanning Control Sets for Constrained Motion Planning in Discrete State Spaces,Mihail Pivtoraiko and Alonzo Kelly
Build a lattice graph:
• Given an origin.
• for 8 neighbor nodes around the
origin, feasible paths are found.
• extend outward to 24 neighbors.
• complete lattice.
Reeds-Shepp Car Model

Sample in state space
• Two layer lattice graph
• Only first layer is different
• Different initial states
Optimal Rough Terrain Trajectory Generation for Wheeled Mobile Robots, Thomas M. Howard Alonzo Kelly 21

Initial state
Comparison
State Space Sampling of Feasible Motions for High-Performance Mobile Robot Navigation in Complex Environments,
Thomas M. Howard, Colin J. Green, and Alonzo Kelly
Sample in
control space
Sample in
state space
Sample in control space
Sample in state space
Initial state Terminal state
Initial state
Terminal state
• Trajectories are denser in the direction of the initial angular velocity.
• Very similar outputs for several distinct inputs.
22

Boundary Value Problem
23

Boundary Value Problem (BVP)
• BVP is the basis of state sampled lattice planning.
• No general solution. Case by case design.
• Often evolve complicated numerical optimization.
• Design a trajectory x t such that:
• x 0 = a
• x T = b
24

• 5th order polynomial trajectory:
• x t = c5t5 + c4t4 + c3t3 + c2t2 + c1t + c0
• Boundary conditions
• Solve: a
b
0
0
0
0
=
0 0 0
T5 T4 T3
0 0 0
0 0 1
T2 T 1
0 1 0
5T4 4T3 3T2
0 0 0
20T3 12T2 6T
2T 1 0
2 0 0
2 0 0
c5
c4
c3
c2
c1
c0
25
Position Velocity Acceleration
t = 0 a 0 0
t = T b 0 0
Boundary Value Problem (BVP)

Optimal Boundary Value Problem (OBVP)
A Computationally Efficient Motion Primitive for Quadrocopter Trajectory Generation, Mark W. Mueller, Markus Hehn, and Raffaello D’Andrea
Dynamic Programming and Optimal Control, D. P. Bertsekas
3
2
01
1, ( ) . T k k k
k
J J J j t dtT  = == 
Objective, minimize the integral of squared jerk:
( , , )k k k ks p v a=
State: Input:
kkuj=
System model:
( , ) ( , , )k s k k k k ks f s u v a j==
Modelling
Solving
By Pontryain’s minimum principle, we first introduce the
costate:
1 2 3,,   =( )
Define the Hamiltonian function:
2
2
1 2 3
1( , , ) ( , )
1
T
sH s u j f s uT
j v a jT

  
=+
= + + +
* * * *( ) ( ( ), ( )), : (0) (0)s t f s t u t given s s==
**( ) ( ( ), ( ), ( ))st H s t u t t=−
()t
is the solution of:
with the boundary condition of:
*( ) ( ( ))T h s T =−
**
()
( ) arg min ( ( ), ( ), )
ut
u t H s t u t t= ( )
and the optimal control input is:
minimum principle
26

Optimal Boundary Value Problem (OBVP)
A Computationally Efficient Motion Primitive for Quadrocopter Trajectory Generation, Mark W. Mueller, Markus Hehn, and Raffaello D’Andrea
Dynamic Programming and Optimal Control, D. P. Bertsekas
3
2
01
1, ( ) . T k k k
k
J J J j t dtT  = == 
Objective, minimize the integral of squared jerk:
( , , )k k k ks p v a=
State: Input:
kkuj=
System model:
Modelling
Solving
By Pontryain’s minimum principle, we first introduce the
costate:
1 2 3,,   =( )
Define the Hamiltonian function:
2
2
1 2 3
1( , , ) ( , )
1
T
sH s u j f s uT
j v a jT

  
=+
= + + +
( , ) ( , , )ss f s u v a j==
* * * *( ) ( ( ), ( )), : (0) (0)s t f s t u t given s s==
**( ) ( ( ), ( ), ( ))st H s t u t t=−
()t
is the solution of:
with the boundary condition of:
*( ) ( ( ))T h s T =−
**
()
( ) arg min ( ( ), ( ), )
ut
u t H s t u t t= ( )
and the optimal control input is:
minimum principle
27

Pontryagin’s minimum principle
A Computationally Efficient Motion Primitive for Quadrocopter Trajectory Generation, Mark W. Mueller, Markus Hehn, and Raffaello D’Andrea
Dynamic Programming and Optimal Control, D. P. Bertsekas
0
( ( )) ( ( ), ( ))
T
J h s T g s t u t dt= + 
Generally:
final state transition cost
Write the Hamiltonian and costate:
( , , ) ( , ) ( , )TH s u g s u f s u=+
1 2 3,,   =( )
We have
Suppose:
s∗: Optimal state
u∗: Optimal input
* * * *( ) ( ( ), ( )), : (0) (0)s t f s t u t given s s==
**( ) ( ( ), ( ), ( ))st H s t u t t=−
()t
is the solution of:
with the boundary condition of:
*( ) ( ( ))T h s T =−
**
()
( ) arg min ( ( ), ( ), )
ut
u t H s t u t t= ( )
and the optimal control input is:
minimum principle
28

Optimal Boundary Value Problem (OBVP)
A Computationally Efficient Motion Primitive for Quadrocopter Trajectory Generation, Mark W. Mueller, Markus Hehn, and Raffaello D’Andrea
Dynamic Programming and Optimal Control, D. P. Bertsekas
3
2
01
1, ( ) . T k k k
k
J J J j t dtT  = == 
Objective, minimize the integral of squared jerk:
( , , )k k k ks p v a=
State: Input:
kj
System equation:
Modelling
Solving
By Pontryain’s minimum principle, we first introduce the
costate:
1 2 3,,   =( )
Define the Hamiltonian function:
Optimal inputOptimal state
The costate is solved as:
2
2
1 2
22
ttT
tt

  
  
−
( )=  +
− − −
The optimal input is solved as:
* * *
()
2
( ) ( ) arg min ( ( ), ( ), )
1
2
jt
u t j t H s t j t t
tt

  
= = ( )
= + +
The optimal state trajectory is solved as:
5 4 3 20
00
* 4 3 2
00
32
0
120 24 6 2
() 24 6 2
62
at t t t v t p
s t t t t a t v
t t t a
  
  

+ + + + +

= + + + +

+ + +
0 0 0(0) , ,s p v a=( )
Initial state:
2
2
1 2 3
**
12
1( , , ) ( , )
1
( , , ) (0, , )
T
s
s
H s u j f s uT
j v a jT
H s u

  
   
=+
= + + +
=− = − −
( , ) ( , , )ss f s u v a j==
29

Optimal Boundary Value Problem (OBVP)
The cost:
2 2 2 2 3 2 41 1 1 1
3 3 4 20J T T T T T     = + + + + +
  
Is solved as:
5 4 3
4 3 2
32
1 1 1
120 24 6
1 1 1
24 6 2
11
62
T T T
p
T T T v
a
T T T




   
   =   
      

2
0 0 0
00
0
1
2
f
f
f
p p v T a Tp
v v v a T
a a a
− − − = − −−
( ) , ,f f fs T p v a=( )
2
23
5
2 3 4
720 360 60
1 360 168 24
60 24 3
T T p
T T T vT T T T a



−   
   = − −    
   −   
This derivation holds for fixed final state:
Similar solution can also be found when s(T) is partially defined
J only depends on T, and the boundary states
(known), so we can even get an optimal T!
How?
Polynomial function root finding problem.
Same solving process holds for
2
0
( ) .
T
kkJ j t dt T=+ 30

Optimal Boundary Value Problem (OBVP)
For fixed final state problem:
0, ( )( ( )) , if s s Th s T otherwise ==
• Previous slides are about fixed final state problem.
• How about the final state is (partially)-free?
• Did you notice where is the boundary condition?
*( ) ( ( ))t h s t =−
Not differentiable
So we discard this condition, and use given x T to directly
solve for unknown variables
5 4 3 20
00
* 4 3 2
00
32
0
120 24 6 2
() 24 6 2
62
at t t t v t p
s t t t t a t v
t t t a
  
  

+ + + + +

= + + + +

+ + +
For (partially)-free final state problem:
( ),igiven s T i I
We have boundary condition for other costate:
*( ( ))( ) ,j
j
h s TT for j is =
Then we solve this problem again.
31

Application

Application

Another example
• Offline BVP, trajectory generation.
• Online search.
• Parametrize the control input
• ω(t) = a + bt + ct2 + dt3 + ... .
• v t =
• Constrained Trajectory Generation
• Numerical difference evaluated Jacobian
Optimal Rough Terrain Trajectory Generation for Wheeled Mobile Robots, Thomas M. Howard Alonzo Kelly
34

Graph search problem
• Up to now, it ahs become a graph search problem.
• Every techniques learned in L2 can be applied here.

Trajectory library
• Single layer lattice planning is a common option for local
collision avoidance.
• No graph search, only trajectory selection.
• Rating each trajectory based on a multi-term cost function.
Initial state
collision risk, information acquisition, comfort, energy, ...
36

Trajectory library
Maximum Likelihood Path Planning for Fast Aerial Maneuvers and Collision Avoidance Ji Zhang, Chen Hu, Rushat Gupta Chadha, and Sanjiv Singh

Heuristic
38

Heuristic design
Principle: solve an easier problem
• Assume no obstacle existence
• Assume no dynamic existence
Planning Long Dynamically Feasible Maneuvers for Autonomous Vehicles, Maxim Likhachev, Dave Ferguson
39

Heuristic design
For every node (state), Ignoring the dynamic model and search the shortest path for it
40

Assume no obstacle existence
For every node (state), solve the OBVP to the planning target state as heuristic function h
• Maintain a priority queue to store all the nodes to be expanded
• The heuristic function h(n) for all nodes are pre-defined
• The priority queue is initialized with the start state XS
• Assign g(XS)=0, and g(n)=infinite for all other nodes in the graph
• Loop
• If the queue is empty, return FALSE; break;
• Remove the node “n” with the lowest f(n)=g(n)+h(n) from the priority queue
• Mark node “n” as expanded
• If the node “n” is the goal state, return TRUE; break;
• For all unexpanded neighbors “m” of node “n”
• If g(m) = infinite
• g(m)= g(n) + Cnm
• Push node “m” into the queue
• If g(m) > g(n) + Cnm
• g(m)= g(n) + Cnm
• end
• End Loop
Accumulate cost
41

Comparison
Euclidean 2D distance
non-holonomic-without-obstacles
Path Planning for Autonomous Vehicles in Unknown Semi-structured Environments, Dmitri Dolgov, Sebastian Thrun,
Michael Montemerlo, James Diebel 42

Planning in Frenet-serret Frame
43

Frenet-serret frame
Optimal trajectories for time-critical street scenarios using discretized terminal manifolds, Moritz Werling, Sören Kammel, Julius Ziegler and Lutz Gröll
Optimal Trajectory Generation for Dynamic Street Scenarios in a Frenet Frame, Moritz Werling, Julius Ziegler, Sören Kammel, and Sebastian Thrun
• dynamic reference frame.
• lateral and longitudinal independently.
• For lane following problem, the problem
is decoupled.
✓ Motion/control parametrization:
quintic polynomial.
✓ Solve the optimal control problem.
2 3 4 5
0 1 2 3 4 5() d d d d d dd t a a t a t a t a t a t= + + + + +
2 3 4 5
0 1 2 3 4 5() s s s s s ss t a a t a t a t a t a t= + + + + +
We only discuss the lateral planning here,
for longitudinal planning, please refer to:
44

Planning in Frenet-serret frame
Lateral trajectory
Initial condition:
Terminate condition:
Lane following:
Recall what we learn previously:
( )000(0)D d d d=
( )() fffD T d d d=
( )( ) 0 0fD T d=
3 4 5
3
2 3 4
4
23
5
3 4 5
6 12 20
d
d
d
T T T a p
T T T a v
T T T a a
   
   =   
      
2 3 4 5
0 1 2 3 4 5() d d d d d dd t a a t a t a t a t a t= + + + + +
2
0 0 0
00
0
1()2
()
f
f
f
d d d T d Tp
v d d d T
a d d
− + + = − +−
45

Planning in Frenet-serret frame
https://pythonrobotics.readthedocs.io/en/latest/modules/path_planning.html#optimal-trajectory-in-a-frenet-frame
Example
46

Hybrid A*
47

Workflow
48

Basic idea
• Online generate a dense lattice costs too much time.
• How about prune some nodes?
• Define a rule to prune: use the grid map.
49
Practical Search Techniques in Path Planning for Autonomous Driving, Dmitri Dolgov, Sebastian Thrun
Path Planning for Autonomous Vehicles in Unknown Semi-structured Environments, Dmitri Dolgov, Sebastian Thrun

Detail
50
• Maintain a priority queue to store all the nodes to be expanded
• The heuristic function h(n) for all nodes are pre-defined
• The priority queue is initialized with the start state XS
• Assign g(XS)=0, and g(n)=infinite for all other nodes in the graph
• Loop
• If the queue is empty, return FALSE; break;
• Remove the node “n” with the lowest f(n)=g(n)+h(n) from the priority queue
• Mark node “n” as expanded
• If the node “n” is the goal state, return TRUE; break;
• For all unexpanded neighbors “m” of node “n”
• If g(m) = infinite
• g(m)= g(n) + Cnm
• Push node “m” into the queue
• If g(m) > g(n) + Cnm
• g(m)= g(n) + Cnm
• end
• End Loop
Find neighbors by forward
integrating the state in the node.
Update the state inside node “m”
Record the state inside node “m”
Choose a proper heuristic according
to previous slides

Heuristic design
51
(a) 2D-Euclidean distance
(b) non-holonomic-without-obstacles
(c) non-holonomic-without-obstacles, bad
performance in dead ends
(d) non-holonomic-without-obstacles  +
holonomic-with-obstacles (2D shortest path)

Other tricks
52
Analytic Expansions: One shot heuristic
Add a state-driven bias towards the searching process
Control space sample (discretization) is kind of low-efficient,
since no target biasing is encoded
How about we manually add (try)
state space sample?

Application
53

Autonomous car
Practical Search Techniques in Path Planning for Autonomous Driving, Dmitri Dolgov, Sebastian Thrun

Autonomous UAV
Robust and Efficient Quadrotor Trajectory Generation for Fast Autonomous Flight, Boyu Zhou, Fei Gao
https://github.com/HKUST-Aerial-Robotics/Fast-Planner
• As a promising front-end
• Careful engineering considerations
• Linear UAV model: nilpotent!
• Sophisticated C++ implementation

Kinodynamic RRT*
56

Review of RRT*
xnew
xnear

xnew
xnear
x1
x2
Review of RRT*

xnew
xnear
x1
x2
Review of RRT*

xnew
xnear
x1
x2
Review of RRT*

xnew
xnear
x1
x2
Review of RRT*

xnew
xnear
x1
x2
Review of RRT*

Workflow
Similar to RRT* but different in details
Kinodynamic RRT*
Input: E, x_init, x_goal
Output: A trajectory T from x_init to x_goal
T.init();
for i = 1 to n do
x_rand ← Sample(E);
X_near ← Near(T, x_rand);
x_min ← ChooseParent(X_near, x_rand);
T.addNode(x_rand);
T.rewire();

Kinodynamic RRT*
Input: E, x_init, x_goal
Output: A trajectory T from x_init to x_goal
T.init();
for i = 1 to n do
x_rand ← Sample(E);
X_near ← Near(T, x_rand);
x_min ← ChooseParent(X_near, x_rand);
T.addNode(x_rand);
T.rewire();
Problems when it comes to motion constraints
1. How to “Sample”
ሶx t = Ax t + Bu t + c
LTI system state-space equation:
Instead of sampling in Euclidean space like
RRT, it requires to sample in full state space.
For example for double integrator systems,
x = p v , A = 0 I 0 0 , B = 0 I

Kinodynamic RRT*
Input: E, x_init, x_goal
Output: A trajectory T from x_init to x_goal
T.init();
for i = 1 to n do
x_rand ← Sample(E);
X_near ← Near(T, x_rand);
x_min ← ChooseParent(X_near, x_rand);
T.addNode(x_rand);
T.rewire();
Problems when it comes to motion constraints
If without motion constraints, Euclidean
distance or Manhattan distance can be used.
In state space with motion constraints,
bringing in optimal control.
A car can not move sideways
2. How to define “Near”

Problems when it comes to motion constraints
2. How to define “Near”
c π = න
0
τ
1 + u t TRu t dt
If bring optimal control, we can define cost functions of
transferring from states to states.
Typically, a quadratic form of
time-energy optimal is adopted.
Two states are near if the cost of transferring from one state to the other is small.
(Note that the cost may be different if transfer reversely)

Problems when it comes to motion constraints
2. How to define “Near”
If we know the arriving time τ and the control policy u(t) of
transferring, we can calculate the cost.
And thankfully, it’s all in classic optimal control solutions.(OBVP)
c π = න
0
τ
1 + u t TRu t dt

Unbounded Optimal control solutions
2.1 Fixed final state x1, fixed final time τ
Where G t is the weighted controllability Gramian:
u∗ t = R−1BTexp AT τ − t G(τ)−1 x1 − ҧx(τ) .
G t = ׬0
t
exp A t − t′ BR−1BTexp AT t − t′ dt′.
Which is the solution to the Lyapunov equation:
ሶG t = AG t + G t AT + BR−1BT, G 0 = 0.
F. Lewis, V. Syrmos. Optimal Control. John Wiley & Sons
optimal control policy u∗ t

Unbounded Optimal control solutions
2.1 Fixed final state x1, fixed final time τ
ҧx t = exp At x0 + ׬0
t
exp A t − t′ cdt′.
And ҧx t describe what the state x would be at time t if no control
input were applied:
Which is the solution to the differential equation:
ሶҧx t = A ҧx t + c, ҧx 0 = x0
F. Lewis, V. Syrmos. Optimal Control. John Wiley & Sons
u∗ t = R−1BTexp AT τ − t G(τ)−1 x1 − ҧx(τ) .

Unbounded Optimal control solutions
2.2 Fixed final state x1, free final time τ
c τ = τ + [x1 − ҧx τ ]T G t −1[x1 − ҧx τ ].
If we want to find the optimal arrival time τ, we do this by filling in the
control policy u∗ t into the cost function c π and evaluating the integral:
d τ = G t −1[x1 − ҧx τ ].
The optimal τ is found by taking the derivative of c τ with respect to τ:
ሶc τ = 1 − 2(Ax1 + c)Td τ − d τ TBR−1BTd τ .
Where

Unbounded Optimal control solutions
2.2 Fixed final state x1, free final time τ
Solve ሶc τ = 0 for τ∗.
Noted that the function c τ may have multiple local minima.
And for a double integrator system, it’s a 4th order polynomial.
Given the optimal arrival time τ∗ as defined above, it again turns into a
fixed final state, fixed final time problem.

Problems when it comes to motion constraints
3. How to “ChooseParent”
Now if we sample a random state, we
can calculate control policy and cost
from those state-nodes in the tree to
the sampled state.
Choose one with the minimal cost and
check x t and u t are in bounds.
If no qualified parent found, sample
another state.
Kinodynamic RRT*
Input: E, x_init, x_goal
Output: A trajectory T from x_init to x_goal
T.init();
for i = 1 to n do
x_rand ← Sample(E);
X_near ← Near(T, x_rand);
x_min ← ChooseParent(X_near, x_rand);
T.addNode(x);
T.rewire();

Problems when it comes to motion constraints
4. How to find near nodes efficiently
Every time we sample a random state
x_rand, it requires to check every node in
the tree to find its parent, that is solving a
OBVP for each node, which is not efficient.
Kinodynamic RRT*
Input: E, x_init, x_goal
Output: A trajectory T from x_init to x_goal
T.init();
for i = 1 to n do
x_rand ← Sample(E);
X_near ← Near(T, x_rand);
x_min ← ChooseParent(X_near, x_rand);
T.addNode(x);
T.rewire();

Problems when it comes to motion constraints
4. How to find near nodes efficiently
If we set a cost tolerance r, we can
actually calculate bounds of the states
(forward-reachable set) that can be
reached by x_rand and bounds of the
states (backward-reachable set) that can
reach x_rand with cost less than r.
And if we store nodes in form of a kd-tree,
we can then do range query in the tree.
Kinodynamic RRT*
Input: E, x_init, x_goal
Output: A trajectory T from x_init to x_goal
T.init();
for i = 1 to n do
x_rand ← Sample(E);
X_near ← Near(T, x_rand);
x_min ← ChooseParent(X_near, x_rand);
T.addNode(x);
T.rewire();

Problems when it comes to motion constraints
4. How to find near nodes efficiently
This formula describes how cost of transferring from state x0 to
state x1 changes with arrival time τ.
We can see that given initial state x0, cost tolerance r and arrival
time τ, the forward-reachable set of x0 is:
c τ = τ + [x1 − ҧx τ ]T G t −1[x1 − ҧx τ ].
x1 |τ + x1 − ҧx τ T G t −1 x1 − ҧx τ < r
= x1 | x1 − ҧx τ T G t −1 r−τ x1 − ҧx τ <1 .
= E ҧx τ , G t r − τ .

Problems when it comes to motion constraints
4. How to find near nodes efficiently
where E x, M is an ellipsoid with center x and
positive definite weight matrix M, formally defined as:
x1 |τ + x1 − ҧx τ T G t −1 x1 − ҧx τ < r
= x1 | x1 − ҧx τ T G t −1 r−τ x1 − ҧx τ <1 .
= E ҧx τ , G t r − τ .
E x, M = x′ | x′ − x TM−1 x′ − x <1 .
Hence, the forward-reachable set is the union of high dimensional ellipsoids
for all possible arrival times τ.

Problems when it comes to motion constraints
4. How to find near nodes efficiently
For simplification,  we sample several τs and calculate
axis-aligned bounding box of the ellipsoids for each τ and
update the maximum and minimum in each dimension:
ςk=1 n min 0 < τ < r ҧx τ k − G τ k,k r − τ , max 0 < τ < r ҧx τ k + G τ k,k r − τ .
Similar for the calculation of the backward-reachable set.

Problems when it comes to motion constraints
4. How to find near nodes efficiently
When do “Near” query and
“ChooseParent” , X_near can
be found from the backward-
reachable set of x_rand.
Kinodynamic RRT*
Input: E, x_init, x_goal
Output: A trajectory T from x_init to x_goal
T.init();
for i = 1 to n do
x_rand ← Sample(E);
X_near ← Near(T, x_rand);
x_min ← ChooseParent(X_near, x_rand);
T.addNode(x);
T.rewire();

Problems when it comes to motion constraints
5. How to “Rewire”
When “Rewire”, we calculate the
forward-reachable set of x_rand,
and solve OBVPs.
Kinodynamic RRT*
Input: E, x_init, x_goal
Output: A trajectory T from x_init to x_goal
T.init();
for i = 1 to n do
x_rand ← Sample(E);
X_near ← Near(T, x_rand);
x_min ← ChooseParent(X_near, x_rand);
T.addNode(x);
T.rewire();

Demos
The green curve takes no account of the obstacles;
The red curve is the result of the kinodynamic trajectory planner;
The blue curve is the first feasible trajectory found by the kinodynamic trajectory planner;
The yellow lines are the control inputs in every control points.

Homework
81

82
Local lattice planner
Homework 1
• For the OBVP problem stated in slides p.25-p.29, please
get the optimal solution (control, state, and time) for
partially free final state case.
• Suppose the position is fixed, velocity and acceleration
are free here.

83
Local lattice planner
Homework 2
• Build an ego-graph of the linear modeled robot.
• Select the best trajectory closest to the planning target.

Thanks for Listening

<!-- course-full-migration:phyai:18-移动机器人运动规划新版-b447c3f7 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 18-移动机器人运动规划新版 · L5

Ph.D. in Robotics
Hong Kong University of Science and Technology
Assistant Professor,Zhejiang University
Fei Gao主讲人
MINIMUM SNAP
TRAJECTORY
GENERATION
Lecture 5

Outline
2
2. Minimum Snap Optimization
3. Closed-form Solution to Minimum Snap
4. Implementation Details
1. Introduction
5. Homework

Introduction
3

• Good for autonomous moving.
• Velocity/higher order dynamics can’t change immediately.
• The robot should not stop at turns.
• Save energy.
4
Why smooth trajectory

Ask: We have the front-end (path finding?), why a back-end necessary?
Ask: The front-end is kinodynamic feasible, why a back-end necessary?
5
Why trajectory generation/optimization
• Path quality.
• Time efficiency.

• Boundary condition: start, goal positions (orientations)
• Intermediate condition: waypoint positions (orientations)
• Waypoints can be found by path planning (A*, RRT*, etc.)
• Introduced in previous 3 lectures
• Smoothness criteria
• Generally translates into minimizing rate of change of “input”
6
Smooth trajectory generation

Minimum Snap
Optimization
7

Differential Flatness
8

The states and the inputs of a quadrotor can be written as algebraic functions
of four carefully selected flat outputs and their derivatives
• Enables automated generation of trajectories
• Any smooth trajectory in the space of flat outputs (with reasonably bounded derivatives)
can be followed by the under-actuated quadrotor
• A possible choice:
• σ = x, y, z, ψ T
• Trajectory in the space of flat outputs:
• σ t = T0, TM → R3 × SO 2
9
Differential Flatness
Minimum Snap Trajectory Generation and Control for Quadrotors, Daniel Mellinger and Vijay Kumar

• Nonlinear dynamics
Newton Equation: m ሷp =
0
0
−mg
+ R
0
0
F1 + F2 + F3 + F4
Euler Equation: I ⋅
ሶωx
ሶωy
ሶωz
+
ωx
ωy
ωz
× I ⋅
ωx
ωy
ωz
=
l(F2 − F4)
l F3 − F1
M1 − M2 + M3 − M4
u1
u2
u3
u4
Quadrotor dynamics
• Quadrotor states
Position, orientation, linear velocity, angular velocity
X = [x, y, z, φ, θ, ψ, ሶx, ሶy, ሶz, ωx, ωy, ωz]T

11
• Quadrotor states
• Position, orientation, linear velocity, angular velocity
X = [x, y, z, φ, θ, ψ, ሶx, ሶy, ሶz, ωx, ωy, ωz]T
• Equation of motions:
m ሷp = −mgzW + u1zB.
ωB =
ωx
ωy
ωz
,    ሶωB = I−1 −ωB × I ⋅ ωB +
u2
u3
u4
• Position, velocity, and acceleration are simply derivatives of the flat outputs
Body angular velocity
viewed in the body frame
Differential Flatness
Minimum Snap Trajectory Generation and Control for Quadrotors, Daniel Mellinger and Vijay Kumar

12
• Orientation
• Quadrotor state:
X = [x, y, z, φ, θ, ψ, ሶx, ሶy, ሶz, ωx, ωy, ωz]T
• From the equation of motion:
zB = t t , t = ሷσ1, ሷσ2, ሷσ3 + g T
• Define the yaw vector (Z-X-Y Euler):
xC = cosσ4, sinσ4, 0 T
• Orientation can be expressed in terms of flat outputs
yB =
zB × xC
zB × xC
, xB = yB × zB RB = xB yB zB
A “no tilt” frame
Differential Flatness
σ = x, y, z, ψ T

13
• Angular velocity
• Quadrotor state:
X = [x, y, z, φ, θ, ψ, ሶx, ሶy, ሶz, ωz, ωy, ωz]T
• Take the derivative of the equation of motion
m ሷp = −mgzW + u1zB. m ሶa = ሶu1zB + ωBW × u1 zB
• Quadrotors only have vertical thrust:
ሶu1 = zB ∙ m ሶa
• We have:
hω = ωBW × zB =
m
u1
ሶa − zB ∙ ሶa zB .
Body angular velocity
viewed in the world frame
Differential Flatness

14
• Angular velocity
• Quadrotor state:
X = [x, y, z, φ, θ, ψ, ሶx, ሶy, ሶz, ωx, ωy, ωz]T
• We have:
hω = ωBW × zB = m u1 ሶa − zB ∙ ሶa zB .
• We know that:
ωBW = ωxxB + ωyyB + ωzzB
• Angular velocities along xB and yB directions can be found as:
ωx = −hω ∙ yB, ωy = hω ∙ xB
Differential Flatness

15
• Angular velocity
• Quadrotor state:
X = [x, y, z, φ, θ, ψ, ሶx, ሶy, ሶz, ωx, ωy, ωz]T
• We have:
hω = ωBW × zB =
m
u1
ሶa − zB ∙ ሶa zB .
• Since ωBW = ωBC + ωCW, where ωBC has no zB component:
ωz = ωBW ∙ zB = ωCW ∙ zB = ሶψzW ∙ zB.
A “no tilt” frame
Differential Flatness

16
• Summary
• Quadrotor state:
X = [x, y, z, φ, θ, ψ, ሶx, ሶy, ሶz, ωx, ωy, ωz]T
• Flat outputs:
• σ = x, y, z, ψ T
• Position, velocity, acceleration:
• Derivatives of flat outputs
• Orientation:
xC = cosσ4, sinσ4, 0 T RB = xB yB zB
• Angular velocity:
ωx = −hω ∙ yB, ωy = hω ∙ xB, ωz = ሶψzw ∙ zB
Differential Flatness
Done. You should only
remember the planning of a
UAV can be done in x, y, z, ψ.

17
Position
Controller
Attitude
Controllerpdes
ሶpdes
ሷpdes
ψdes
u2, u3, u4
p, ሶp φ, ωx, θ, ωy, ψ, ωz
φc, θc, ψdesTrajectory
planner
zb
xb
yb
Nonlinear dynamics
Newton Equation: m ሷp =
0
0
−mg
+ R
0
0
F1 + F2 + F3 + F4
Euler Equation: I ⋅
ሶωx
ሶωy
ሶωz
+
ωx
ωy
ωz
× I ⋅
ωx
ωy
ωz
=
l(F2 − F4)
l F3 − F1
M1 − M2 + M3 − M4
Close the planning-control loop
u1

• Flat outputs:
• σ = x, y, z, ψ T
• Trajectory in the space of flat outputs:
• σ t = T0, TM → R3 × SO 2
• Polynomial functions can be used to specify trajectories in the space of flat outputs
• Easy determination of smoothness criterion with polynomial orders
• Easy and closed form calculation of derivatives
• Decoupled trajectory generation in three dimensions
18
Polynomial Trajectories

Minimum-snap
19

• Design a trajectory x t such that:
• x 0 = a
• x T = b
• Smoothness ensured by parametrization
20
Smooth 1D Trajectory
Just a simple BVP
Boundary condition
Smoothness criteria

• 5th order polynomial trajectory:
• x t = p5t5 + p4t4 + p3t3 + p2t2 + p1t + p0
• Boundary conditions
• Solve: a
b
0
0
0
0
=
0 0 0
T5 T4 T3
0 0 0
0 0 1
T2 T 1
0 1 0
5T4 4T3 3T2
0 0 0
20T3 12T2 6T
2T 1 0
2 0 0
2 0 0
p5
p4
p3
p2
p1
p0
21
Position Velocity Acceleration
t = 0 a 0 0
t = T b 0 0
Smooth 1D Trajectory
Trajectory parametrization
No intermediate condition

• Smooth the corners of straight line segments.
• Preferred constant velocity motion at v.
• Preferred zero acceleration.
• Requires special handling of  short segments.
22
Smooth Multi-Segment Trajectory
Intermediate
conditions

• Generate each 5th order polynomial independently:
• x t = p5t5 + p4t4 + p3t3 + p2t2 + p1t + p0
• Boundary conditions
• Solve:
23
Position Velocity Acceleration
t = 0 a v0 0
t = T b vT 0
a
b
v0
vT
0
0
=
0 0 0
T5 T4 T3
0 0 0
0 0 1
T2 T 1
0 1 0
5T4 4T3 3T2
0 0 0
20T3 12T2 6T
2T 1 0
2 0 0
2 0 0
p5
p4
p3
p2
p1
p0
Smooth Multi-Segment 1D Trajectory

24
Smooth 3D Trajectory
• Boundary condition: start, goal positions (orientations)
• Intermediate condition: waypoint positions (orientations)
• Waypoints can be found by path planning (A*, RRT*, etc)
• Introduced in previous 3 lectures
• Smoothness criterion
• Generally translates into minimizing rate of change of “input”

• Explicitly minimize certain derivatives in the space of flat outputs
• Quadrotor dynamics
25
Derivative Translation Rotation Thrust
0 Position
1 Velocity
2 Acceleration Rotation
3 Jerk Angular Velocity Thrust
4 Snap Angular Acceleration Differential Thrust
Optimization-based Trajectory Generation

• Explicitly minimize certain derivatives in the space of flat outputs
• Minimum jerk: minimize angular velocity, good for visual tracking
• Minimum snap: minimize differential thrust, saves energy
26
Derivative Translation Rotation Thrust
0 Position
1 Velocity
2 Acceleration Rotation
3 Jerk Angular Velocity Thrust
4 Snap Angular Acceleration Differential Thrust
Optimization-based Trajectory Generation

• Multi-segment minimum snap trajectory
27
Optimization-based Trajectory Generation

Formulation:
f t =
f1 t ሶ= ෍
i=0
N
p1,iti
f2 t ሶ= ෍
i=0
N
p2,iti
T0 ≤ t ≤ T1
T1 ≤ t ≤ T2
⋮
fM t ሶ= ෍
i=0
N
pM,iti
⋮
TM−1 ≤ t ≤ TM
Minimum Snap Trajectory Generation
28
• Each segment is a polynomial.
• No need to fix the order, but keep the same order
make this problem simpler.
• Time durations for each segment must be known!

Minimum Snap Trajectory Generation
Constraints:
• Derivative constraints:     ቐ
fj (k) Tj−1 = x0, j (k)
fj (k) Tj = xT, j (k) • Continuity constraints:  fj (k) Tj = fj+1 (k) Tj
......
0P
1P
2P
2NP −
1NP −
NP
( )1Rt
( )2Rt
( )1NRt−
( )NRt
1T
2T
1NT −
NT

Minimum Snap Trajectory Generation
How to determine the trajectory order?
• Ensure smoothness at an order.
• Ensure continuity at an order.
• Minimize control input at an order.
This three items are not coupled!
Smoothness means its derivative is continuous!
......
0P
1P
2P
2NP −
1NP −
NP
( )1Rt
( )2Rt
( )1NRt−
( )NRt
1T
2T
1NT −
NT

• Minimum degree polynomial to ensure smoothness for one-segment trajectory:
• Minimum jerk: N = 2 * 3(jerk)  - 1 = 5
• Minimum snap: N = 2 * 4(snap) - 1 = 7
• Minimum degree polynomial to ensure smoothness for k-segment trajectory:
Minimum Snap Trajectory Generation
Minimum jerk:
Constraints num: 3 + 3 + (k-1) = k + 5
Unknowns num: (N+1) * k
(N + 1) ∗ k = k + 5 N =
5
k...
0P
1P
2P
2NP −
1NP −
NP
( )1Rt
( )2Rt
( )1NRt−
( )NRt
1T
2T
1NT −
NT

Minimum Snap Trajectory Generation
Note different timeline
0 T0, 0 T1, 0 T2, 0 TNTN−1, 0⋯
Many relative timeline
Numerical stable
Implementation, homework
0 T0 T1 T2 TNTN−1⋯
One common timeline
Mathematical clear
Problem formulation, lecture slides

33
• Cost function for one polynomial segment:
f t = ෍
i
piti
⟹ f 4 t = ෍
i≥4
i i − 1 i − 2 i − 3 ti−4pi
⟹ f 4 t 2 = ෍
i≥4,l≥4
i i − 1 i − 2 i − 3 l l − 1 l − 2 l − 3 ti+l−8pi pl
⟹ J T = න
Tj−1
Tj
f4 t 2 dt = ෍
i≥4,l≥4
i i − 1 i − 2 i − 3 j l − 1 l − 2 l − 3
i + l − 7 (Tj i+l−7 − Tj−1 i+l−7)pi pl
⟹ J T = න
Tj−1
Tj
f4 t 2 dt
=
⋮
pi
⋮
T ⋮
⋯ i i − 1 i − 2 i − 3 l l − 1 l − 2 l − 3 i + l − 7 Ti+l−7 ⋯
⋮
⋮
pl
⋮
⟹ Jj T = pj TQjpj Minimize this!
Minimum Snap Trajectory Generation

34
• Derivative constraint for one polynomial segment
• Also models waypoint constraint (0th order derivative)
fj (k) Tj = xj (k)
⇒ ෍
i≥k
i!
i − k ! Tj i−kpj,i = xT,j (k)
⇒ ⋯ i! i − k ! Tj i−k ⋯ ⋮ pj,i
⋮
= xT,j (k)
⇒
⋯ i! i − k ! Tj−1 i−k ⋯
⋯ i! i − k ! Tj i−k ⋯
⋮
pj,i
⋮
=
x0,j (k)
xT,j (k)
⇒ Ajpj = dj
Minimum Snap Trajectory Generation
x t = p5t5 + p4t4 + p3t3 + p2t2 + p1t + p0
x 0 = ⋯ , x T = ⋯
ሶx 0 = ⋯ , ሶx T = ⋯
ሷx 0 = ⋯ , ሷx T = ⋯
⋮
p0 = ⋯ ,
p5T5 + p4T4 + p3T3 + p2T2 + p1T + p0 = ⋯
[T5, T4, T3, T2, T, 1]
p5
p4
p3
p2
p1
p0
= ⋯

35
• Continuity constraint between two segments:
• Ensures continuity between trajectory segments when
no specific derivatives are given
fj (k) Tj = fj+1 (k) Tj
⇒ ෍
i≥k
i!
i − k ! Tj i−kpj,i − ෍
l≥k
l!
l − k ! Tj l−kpj+1,l = 0
⇒ ⋯ i! i − k ! Tj i−k ⋯ − l! l − k ! Tj l−k ⋯
⋮
pj,i
⋮
pj+1,l
⋮
= 0
⇒ Aj − Aj+1
pj
pj+1 = 0
Minimum Snap Trajectory Generation

36
• Constrained quadratic programming (QP) formulation:
min
p1
⋮
pM
T Q1 0 0
0 ⋱ 0
0 0 QM
p1
⋮
pM
s. t. Aeq
p1
⋮
pM
= deq
Minimum Snap Trajectory Generation
It’s a typical convex optimization program.

37
Experimental validation

Convex Optimization
38

39
Convex function and convex set
Convex function
Convex set
Courtesy: Convex Optimization, Daniel Palomar, HKUST
• A function f: Rn ⟶ R is said to be convex if the domain, dom f,
is convex and for any x, y ∈ dom f and 0 ≤ θ ≤ 1,
f θx + 1 − θ y ≤ θf x + 1 − θ f(y)
• A set y ∈ Rn is said to be convex if the line segment
between any two points is in the set: for any x, y ∈ C
and 0 ≤ θ ≤ 1,
θx + 1 − θ y ∈ C.
• f is strictly convex if the inequality is strict for 0 < θ < 1.
• f is concave if −f is convex.

Convex optimization
• Optimization problem in standard form
x ∈ Rn is the optimization variable
f0: Rn → R is the objective function
fi: Rn → R, i = 1, ... , m are inequality constraint
functions
hi: Rn → R, i = 1, ... , p are equality constraint
functions
• Convex optimization problem in standard form:
• Local and goal optima: any locally optimal point of a convex
problem is globally optimal.
• Most problems are not convex when formulated.
• Reformulating a problem in convex form is an art, there is no
systematic way.
minimize
x
f0(x)
subject to      fi x ≤ 0 i = 1, ... , m
hi x = 0 i = 1, ... , p
minimize
x
f0(x)
subject to      fi x ≤ 0 i = 1, ... , m
Ax = b
where f0, f1, ... , fm are convex and equality constraints are affine.

Convex optimization
• Optimization problem in standard form
x ∈ Rn is the optimization variable
f0: Rn → R is the objective function
fi: Rn → R, i = 1, ... , m are inequality constraint
functions
hi: Rn → R, i = 1, ... , p are equality constraint
functions
• Convex optimization problem in standard form:
• Local and goal optima: any locally optimal point of a convex
problem is globally optimal.
• Most problems are not convex when formulated.
• Reformulating a problem in convex form is an art, there is no
systematic way.
minimize
x
f0(x)
subject to      fi x ≤ 0 i = 1, ... , m
hi x = 0 i = 1, ... , p
minimize
x
f0(x)
subject to      fi x ≤ 0 i = 1, ... , m
Ax = b
where f0, f1, ... , fm are convex and equality constraints are affine.

42
Disciplined convex optimization programs
Linear Programming (LP) Quadratic Programming (QP)
minimize
x
cTx + d
subject to      Gx ≤ h
Ax = b
minimize
x
Τ1 2 xTPx + qTx + r
subject to      Gx ≤ h
Ax = b
Quadratically Constrained QP (QCQP) Second-Order Cone Programming (SOCP)
minimize
x
Τ1 2 xTP0x + q0 Tx + r0
subject to      Τ1 2 xTPix + qi Tx + ri ≤ 0 i = 1, ... , m
Ax = b
minimize
x
fTx
subject to      Aix + bi ≤ ci Tx + di i = 1, ... , m
Fx = g
• Convex problem: affine objective and constraint functions. • Convex problem (assuming P ∈ Sn ≥ 0): convex quadratic objective and affine constraint functions.
• Convex problem (assuming Pi ∈ Sn ≥ 0): convex quadratic
objective and constraint functions.
• Convex problem: linear objective and second-order
cone constraints
• For Ai row vector, it reduces to an LP.
• For ci = 0, it reduces to a QCQP.
• More general than QCQP and LP.

Closed-form
Solution to
Minimum Snap
43

44
• Direct optimization of polynomial trajectories is numerically unstable
• A change of variable that instead optimizes segment endpoint derivatives is preferred
• We have Mjpj = dj, where Mj is a mapping matrix that maps polynomial coefficients to
derivatives
J =
d1
⋮
dM
T
M1 0 0
0 ⋱ 0
0 0 MM
−T Q1 0 0
0 ⋱ 0
0 0 QM
M1 0 0
0 ⋱ 0
0 0 MM
−1 d1
⋮
dM
Decision variable mapping
Polynomial Trajectory Planning for Aggressive Quadrotor Flight in Dense Indoor Environments, Charles Richter, Adam Bry, and Nicholas Roy
J =
p1
⋮
pM
T Q1 0 0
0 ⋱ 0
0 0 QM
p1
⋮
pM

45
J =
d1
⋮
dM
T
M1 0 0
0 ⋱ 0
0 0 MM
−T Q1 0 0
0 ⋱ 0
0 0 QM
M1 0 0
0 ⋱ 0
0 0 MM
−1 d1
⋮
dM
Decision variable mapping
Polynomial Trajectory Planning for Aggressive Quadrotor Flight in Dense Indoor Environments, Charles Richter, Adam Bry, and Nicholas Roy
J =
p1
⋮
pM
T Q1 0 0
0 ⋱ 0
0 0 QM
p1
⋮
pM
Mjpj = dj
5 4 3 2
4 3 2
32
0 0 0 0 0 1
0 0 0 0 1 0
0 0 0 2 0 0
1
5 4 3 2 1 0
20 12 6 2 0 0
M T T T T T
T T T T
T T T



=




x′ t = 5p5t4 + 4p4t3 + 3p3t2 + 2p2t + p1
x t = p5t5 + p4t4 + p3t3 + p2t2 + p1t + p0
x′′ t = 20p5t3 + 12p4t2 + 6p3t + 2p2

46
• Use a selection matrix C to separate free (dP) and constrained (dF) variables
• Free variables : derivatives unspecified, only enforced by continuity constraints
• Turned into an unconstrained quadratic programming that can be solved in
closed form:
J = dF TRFFdF + dF TRFPdP + dP TRPFdF + dP TRPPdP
dP ∗ = −RPP −1RFP T dF
J = dF dP T CM−TQM−1CT dF dP = dF dP T RFF RFP RPF RPP dF dP
R
Fixed and free variable separation
CT dF dP = d1 ⋮ dM

47
d1
⋮
dM
= CT dF dP
d0,1 (0)
d0,1 (1)
d0,1 (2)
d0,1 (3)
dT,1 (0)
dT,2 (0)
dT,2 (1)
dT,2 (2)
dT,2 (3)
dT,1 (1)
dT,1 (2)
dT,1 (3)
d0,j (k) Index of segment
Index of derivative
Fixed derivatives: fixed start, goal state,
and intermediate positions
Free derivatives: all derivatives at
intermediate connections.
Time index
d0,1 (0)
d0,1 (1)
d0,1 (2)
d0,1 (3)
dT,2 (0)
dT,2 (1)
dT,2 (2)
dT,2 (3)
dT,1 (0)
dT,1 (1)
dT,1 (2)
dT,1 (3)
d0,2 (0)
d0,2 (1)
d0,2 (2)
d0,2 (3)
d0,1 (0)
d0,1 (1)
d0,1 (2)
d0,1 (3)
dT,1 (0)
dT,1 (1)
dT,1 (2)
dT,1 (3)
d0,2 (0)
d0,2 (1)
d0,2 (2)
⋮
16x1 12x1CT:16x12
1
=
1
1
1
1
1
Continuity constraints
are implicitly enforced
via the selection matrix
Build the selection matrix

• Final trajectory
48
Ask: how to get these waypoints?
Same results as convex optimization

49
• path planning + trajectory generation
• Low complexity solution
• Path planning can be more efficient since it’s in a much lower dimension state space.
We already know how to fit the
polynomial for given waypoints
Then how to get these collision-free
waypoints?  → the role of path planning
Hierarchical approach

Ask: How to Ensure Collision-Free Trajectories?
50
Problem: safety issue

• The initial path is collision-free.
• We can approach the trajectory to the path iteratively.
• This is done by adding intermediate waypoints
Iterative approach

RRT* + minimum snap

Experimental validation

54
Better solutions?

Step 2. search a flight corridor
Step 3. inflate flight corridorStep 4. generate dynamically-feasible
trajectories that fits entirely within the
flight corridor
Step 1. detect obstacles
55
Smooth Trajectory Generation with Guaranteed Obstacle Avoidance

• Instant linear  constraints:
⎯ Start, goal state constraint (Ap = b)
⎯ Transition point constraint (Ap = b, Ap ≤ b)
⎯ Continuity constraint(Api = Api+1)
• Interval linear constraints:
⎯ Boundary constraint (A t p ≤ b, ∀t ∈ [tl, tr])
⎯ Dynamic constraint (A t p ≤ b, ∀t ∈ [tl, tr])
o Velocity constraints
o Acceleration constraints
56
Smooth Trajectory Generation with Guaranteed Obstacle Avoidance

• Iteratively check extremum and add extra constraints.
yb y
t
• Iterative solving is time consuming.
• If strictly no feasible solution meets all constraints.
We have to run 10 iterations to determine the
status of the solution ?
• Adding numerous constraints at discrete time ticks.
• Always generates over-conservative trajectories.
• Too many constraints, the computational
burden is high.
A hybrid method for online trajectory planning of mobile robots in cluttered environments, L Campos-Macías, RAL 2017
Online generation of collision-free trajectories for quadrotor flight in unknown cluttered environments, J. Chen, ICRA 2016
57
How to make constraints globally activated

58
Solution 1

Solution 2

Implementation
Details
60

Convex Solvers
61

Solve a convex trajectory generation program
• You target is to formulate a trajectory generation problem
into Disciplined convex optimization programs in P.41.
• Many off-the-shelf can help you solve them.
• Choose a proper solver according to your requirement.
http://cvxr.com/cvx/
CVX
https://www.mosek.com/
Mosek
http://pages.cs.wisc.edu/~swright/ooqp/
OOQP
https://www.gnu.org/software/glpk/
GLPK
Matlab wrapper. Let you write down the
convex program like mathematical
equations, then call other solvers to solve
the problem.
Very robust convex solvers, can solve almost all
kinds of convex programs. Can apply free
academic license. Only library available (x86).
Very fast, robust QP solver. Open sourced. Very fast, robust LP solver. Open sourced.

Numerical Stability
63

Normalization
• Time normalization
• Some very small time durations may break the generation entirely.
• Scale short time durations to a normal number (1.0).
• Or adding scale factor to all piece of the curve.
• Problem scale (spatial) normalization
• If the problem is underlying for large-scale scene.
• Such as waypoints with x = 100.0 m
• Consider solve a tiny problem (a sandbox), and re-scale the solution back.
f t =
෍
i=0
N
p1,i
t − T0
T1 − T0
i
෍
i=0
N
p2,i
t − T1
T2 − T1
i
T0 ≤ t ≤ T1
T1 ≤ t ≤ T2
⋮
෍
i=0
N
pM,i
t − TM−1
TM − TM−1
i ⋮
TM−1 ≤ t ≤ TM
These two operations highly increase the numerical stability in practice.
Use relative timeline!

Other engineering stuff
Efficiency comparison
2. Is closed-form solution always better?
• When matrix operation is expansive, the numerical
convex solver is much more robust.
• Modern solver (Mosek) has pretty good stability.
1. Solve 3 axis independently, or together?
min
p1
⋮
pM
T Q1 0 0
0 ⋱ 0
0 0 QM
p1
⋮
pM
s. t. Aeq
p1
⋮
pM
= deq
• Typically, solving 3 small-scaled problems is better
(stable, faster) than 1 large-scaled problem.
• Coupled generation may add different weighting
into 3 axis.
3. Is polynomial can do anything?
• Almost, but not all.
• One can prove that the polynomial function (with
several order) is the best solution for minimize single
squared control input. But when things come to
it’s not (out of this course’s scope).
J = න
0
T
ρ1 ∙ jerk2(t) + ρ1 ∙ snap2(t)dt.

Time Allocation
66

• Piecewise trajectory depends on a piecewise time allocation.
• Time allocation significantly affect the final trajectory.
• How to get a proper time allocation?
Problem Definition

• Use “trapezoidal velocity” time profile to get time durations for each pieces.
• Assume in every piece, accelerate to max. velocity -> de-accelerate to 0.
• Accelerate + max. velocity + de-accelerate.
• Use expected average velocity to get time durations for each pieces.
t
v
• Far away from optimal.
• Only get conservative time profile.
• Has no reaction to environmental styles
Online generation of collision-free trajectories for quadrotor flight in unknown cluttered environments, J. Chen, ICRA 2016
Fast, dynamic trajectory planning for a dynamically stable mobile robot, M. Shomin, IROS 2014
Naïve solution

Naïve solution
t
v • Looks stupid for one piece.
• Works fine in corridor based trajectory generation.
• Overlapping regions in corridor provides large auto-adjustment space.

Iterative numerical solution
Penalize time duration
in the overall cost
• Minimize this objective function J
• Get the gradient to T numerically

K=500
K=50000
Iterative numerical solution
• Varying segment time ratio
• Varying total time
• Varying segment time ration
• Fixed total time
Dynamic limit?
• Unconstrained, find the best time
allocation, fix the ratio.
• scale the total trajectory time
preserving the optimal ratio.
• until a constraint becomes active.

Homework
73

Implement minimum snap in Matlab or C++/ROS
Homework 1.1: In matlab, use the ‘quadprog’ QP solver, write down a minimum snap trajectory generator
Homework 1.2: In matlab, generate minimum snap trajectory based on the closed form solution
Homework 2.1: In C++/ROS, use the OOQP solver, write down a minimum snap trajectory generator
Homework 2.2: In C++/ROS, use Eigen, generate minimum snap trajectory based on the closed form solution
• Choose one homework. I suggest the first one.
• I highly suggest you finish all these options, since
they are more than fundamental in planning.

Matlab homework expectation

C++/ROS homework expectation

Thanks for Listening

<!-- course-full-migration:phyai:18-移动机器人运动规划新版-c939b59a -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 18-移动机器人运动规划新版 · L6

Ph.D. in Robotics
Hong Kong University of Science and Technology
Assistant Professor,Zhejiang University
Fei Gao主讲人
SOFT AND HARD
CONSTRAINED TRAJECTORY
OPTIMIZATION
Lecture 6

Outline
2. Soft-constrained Optimization
3. Hard-constrained Optimization
1. Introduction
5. Homework
4. Case Study

Introduction

Minimum snap trajectory optimization
• We only constrain intermediate waypoints of
the trajectory should pass.
• Computational cheap and easy to implement.
• No constraints on the trajectory itself.
• The “overshoot” of the trajectory unavoidable.
The basic minimum snap framework is good for smooth curve
generation, not for collision avoidance.

Minimum snap with safety constraints
Adding forces
Adding bounds

Hard/ Soft constraints
min ( )
. . ( ) , 1, ,
( ) , 1, ,
ii
jj
fx
s t g x c i n
h x d j n
==
=
Equality constraints
Inequality constraints Required to be strictly satisfied.
12min ( ) ( ) ( )f x g x h x+  + 
• Penalty terms / loss functions.
• Constraints which are preferred but not strictly required.
• Various kinds of loss functions.
L2 loss L1 loss Huber loss Barrier function

Hard-constrained
Optimization

Corridor-based Trajectory
Optimization

Step 4. generate trajectories in corridor Step 3. inflate flight corridor
Step 2. search a flight corridorStep 1. detect obstacles
min pTHp
s.t.  Aeqp = beq
Alqp ≤ blq
• Differential flatness property
x, y, z, ሶx, ሶy, ሶz, ∅, θ, φ, p, q, r → {x, y, z, φ}
• Piecewise polynomial trajectory
fμ(t) =
σj=0 N p1j(t − T0)j T0 ≤ t ≤ T1
σj=0 N p2j(t − T1)j T0 ≤ t ≤ T1
⋮ ⋮
σj=0 N pMj(t − TM−1)j T0 ≤ t ≤ T1
• Cost function (minimum jerk)
• Boundary constrains
• Continuity constrains
• Safety constrains
J = ෍
μ∈{x,y,z}
න
0
T dkfμ(t)
dtk
2
dt
Quadratic Program
Corridor-based Smooth Trajectory Generation
Online generation of collision-free trajectories for quadrotor flight in unknown cluttered environments, Jing Chen et al.

• Instant linear  constraints:
⎯ Start, goal state constraint (Ap = b)
⎯ Transition point constraint (Ap = b, Ap ≤ b)
⎯ Continuity constraint(Api = Api+1)
• Interval linear constraints:
⎯ Boundary constraint (A t p ≤ b, ∀t ∈ [tl, tr])
⎯ Dynamic constraint (A t p ≤ b, ∀t ∈ [tl, tr])
o Velocity constraints
o Acceleration constraints
Problem formulation

Many advantages:
• Efficiency: path search in the reduced graph, convex optimization
in the corridor are efficient.
• High quality: corridor provides large optimization freedom.
Advantages
min pTHp
s.t.  Aeqp = beq
Alqp ≤ blq
Quadratic Program

• Iteratively check extremum and add extra constraints.
yb y
t
• Iterative solving is time consuming.
• If strictly no feasible solution meets
all constraints. We have to run 10
iterations to determine the status of
the solution ?
Online generation of collision-free trajectories for quadrotor flight in unknown cluttered environments, Jing Chen et al.
Problem:
All constraints are enforced on piecewise joint points only, how to guarantee they are
active along all the trajectory ?
Disadvantages
• Checking extremum is yet another polynomial root finding problem.
• Up to quartic function, it’s easy.
• Higher order polynomials need numerical solutions.
f(x) = ax4 + bx3 + cx2 + dx + e

Polynomial roots finding
Matlab function “roots”
For a general polynomial function: p(x) = xn + an−1xn−1 + ⋯ + a1x + a0,
It has the companion matrix:
The characteristic polynomial det(xI − A) of A is the polynomial p(x).
0
1
2
1
0 0 0
1 0 0
0 1 0
0 0 1 n
a
a
Aa
a −
−
−
=−


−

Bezier Curve Optimization

• Use Bernstein polynomial basis.
• Change to basis of the trajectory from monomial polynomial to Bernstein polynomial
• Bézier curve is just a special polynomial, it can be mapped to monomial polynomial by:
. And all previous derivations still hold.
Pj t = pj 0 + pj 1t + pj 2t2 + ⋯ + pj ntn Bj t = cj 0bn0 t + cj 1bn1 t + ⋯ + cj nbnn t = ෍ i=0
n
cj ibni t
bni t = n i ∙ ti ∙ (1 − t)n−i
Bézier curve
Trajectory basis changing
p = M ∙ c
For 6 order:

Properties:
• Endpoint interpolation. The Bezier curve always starts at the first control point, ends at the last
control point, and never pass any other control points.
• Convex hull. The Bezier curve B(t) consists of a set of control points ci are entirely confined
within the convex hull defined by all these control points.
• Hodograph. The derivative curve B′(t) of a Bezier curve B(t) is called as hodograph, and it is
also a Bezier curve with control points defined by n ∙ (ci+1 − ci), where n is the degree.
• Fixed time interval. A Bezier curve is always defined on [0,1]
Trajectory basis changing

p0
p1
p2
p3
p4
p5
• The flight corridor consists of convex polygons.
• Each cube corresponds to a piece of Bezier curve.
• Control points of this curve are enforced inside the polygon.
• The trajectory is entirely inside the convex hull of all points.
The trajectory is entirely inside the flight corridor.
Convex hull property

Define higher order (lth) control points:
• Boundary Constraints:
• Continuity Constraints:
• Safety Constraints:
• Dynamical Feasibility Constraints:
Stack all of these
A typical convex QP
formulation.
We only solve this program once
to determine whether there is a
qualified trajectory exists.
Trajectory Generation Formulation

Simulation results

Online Safe Trajectory Generation For Quadrotors Using Fast Marching Method and Bernstein Basis Polynomial, Fei Gao et al.
Source code released at: https://github.com/HKUST-Aerial-Robotics/Btraj A complete UAV online motion planning framework
Experimental results

Other Options
21

• Adding numerous constraints at discrete time ticks.
• Piecewise-constant accelerations at each tick.
• QP program solution.
• Always generates over-conservative trajectories.
• Too many constraints, the computational burden is high.
A hybrid method for online trajectory planning of mobile robots in cluttered environments, L Campos-Macías et. al
Dense constraints

Dense constraints
A hybrid method for online trajectory planning of mobile robots in cluttered environments, L Campos-Macías et. al

Mixed-integer quadratic program trajectory generation for heterogeneous quadrotor teams, D. Mellinger et al.
Mixed integer optimization
• Mixed-integer QP.
• ‘Big M’ method.
• Super slow.
⋯
12
21
12
21
12
21
: ( ) ( )
( ) ( )
( ) ( )
( ) ( )
( ) ( )
( ) ( )
k k k x
k k x
k k y
k k y
k k z
k k z
t x t x t d
or x t x t d
or y t y t d
or y t y t d
or z t z t d
or z t z t d
 − 
−
−
−
−
−
1 2 0
2 1 1
1 2 2
2 1 3
1 2 4
2 1 5
5
0
: ( ) ( )
( ) ( )
( ) ( )
( ) ( )
( ) ( )
( ) ( )
5, 100000
{0,1}
k k k x
k k x
k k y
k k y
k k z
k k z
i
i
i
t x t x t c M d
x t x t c M d
y t y t c M d
y t y t c M d
z t z t c M d
z t z t c M d
cM
c
=
 − −  
− −  
− −  
− −  
− −  
− −  
==



Dense constraints
Mixed-integer quadratic program trajectory generation for heterogeneous quadrotor teams, D. Mellinger et al.

Soft-constrained
Optimization
26

Distance-based Trajectory
Optimization
27

Low clearance
Hard-constrained methods Soft-constrained methods
Vison-based drone:
• Limited sensing range and quality
• Noisy depth estimation
Hard-constrained method:
• Treat all free space equally
• Solution space is sensitive to noise
Motivation

• Differential flatness property
x, y, z, ሶx, ሶy, ሶz, ∅, θ, φ, p, q, r → {x, y, z, φ}
J = Js + Jc + Jd
= λ1 J1 +        λ2J2 +        λ3J3
Smoothness cost Collision cost Dynamical cost
• Objective function
fμ(t) =
σj=0 N p1j(t − T0)j T0 ≤ t ≤ T1
σj=0 N p2j(t − T1)j T0 ≤ t ≤ T1
⋮ ⋮
σj=0 N pMj(t − TM−1)j T0 ≤ t ≤ T1
• Piecewise polynomial trajectory
Problem formulation
• Smoothness cost: minimum snap formulation
Js = ෍
μ∈{x,y,z}
න
0
T dkfμ(t)
dtk
2
dt
= dF dP T CTM−TQM−1C dF dP = dF dP T RFF RFP RPF RPP dF dP
• Collision cost: penalize on the distance to nearest obstacle
Jc = න
T0
TM
c p t ds
= σk=0 T/δt c p Tk v t δt, Tk = T0 + kδt
• Dynamical Cost: penalize on the velocity and acceleration
where exceeds limits (similar to collision term).

• The Jacobian with respect to free derivatives dpμ is:
Objective/Jacobian evaluation
• Collision cost: penalize on the distance to nearest obstacle
Jc = න
T0
TM
c p t ds
= σk=0 T/δt c p Tk v t δt, Tk = T0 + kδt
• Smoothness cost: minimum snap formulation
Js = ෍
μ∈{x,y,z}
න
0
T dkfμ(t)
dtk
2
dt
= dF dP T CTM−TQM−1C dF dP = dF dP T RFF RFP RPF RPP dF dP
• The Jacobian with respect to free derivatives dpμ is:
αJs
αdpμ
= 2dF T RFP + 2dP T RPP
Distance penalty at a point along the trajectory
αJc
αdpμ
= ෍
k=0
T/δt
∀μc p Tk v F + c p Tk
vμ
v G δt , μ ∈ {x, y, z}
Ldp is the right block of matrix M−1C which corresponds
to the free derivatives on the μ axis dpμ.
F = TLdp, G = TVmLdp.
∀μc ∙ is the gradient in μ axis of the collision cost.
Vm maps the coefficients of the position to the
coefficients of the velocity.  T = [Tk 0, Tk 1, ⋯ , Tk n]

Euclidean signed distance field (ESDF)
Use exponential function as cost function c,  to
prevent trajectory from be near to obstacle
Penalty explosion
near obstacles
v vmax
• Dynamical Cost

Numerical optimization
minimize f(x)
⚫ Produce sequence of points x k ∈ dom f, k = 0,1, ...with
f x k → p⋆
⚫ Can be interpreted as iterative methods for solving optimality condition
∇f x⋆ = 0

Descent method
xk+1 = xk + tk∆xk with f xk+1 < f(xk)
⚫ Other notations: x+ = x + t∆x, x ≔ x + t∆x
⚫ ∆x is the step, or search direction; t is the step size, or step length
General descent method
given a starting point x ∈ dom f.
repeat
1. Determine a descent direction ∆x.
2. Line search. Choose a step size t > 0.
3. Update. x ≔ x + t∆x.
until stopping criterion is satisfied.

Line search
Line search types
exact line search: t = argmint>0f x + t∆x
backtracking line search (with parameters α ∈ (0, Τ1 2), β ∈ 0,1 )
⚫ starting at t = 1, repeat t ≔ βt until
f x + t∆x < f x + αt∇f x T∆x
⚫ graphical interpretation: backtrack until t ≤ t0

First-order method
Gradient descent method
General descent method with ∆x = −∇f(x)
⚫ Stopping criterion usually of the form ∇f x 2 ≤ ε
given a starting point x ∈ dom f.
Repeat
1. ∆x ≔ −∇f x .
2. Line search. Choose step size t via exact or backtracking line search.
3. Update. x ≔ x + t∆x.
until stopping criterion is satisfied.

Second-order method
Newton method
Taylor expansion at x k , and second − order similarity ∆x = −∇2f(x)−1∇f(x)
⚫ Stopping criterion usually of the form ∇f x 2 ≤ ε
⚫ ∇2f(x) is the Hessian matrix of the f(x) at x
⚫ For Gauss-newton: ∇2f x ≈ Jf TJf, Jf is Jacobi matrix, ∆x = −(Jf TJf)−1 Jf T
given a starting point x ∈ dom f.
Repeat
1. ∆x ≔ −∇2f(x)−1∇f(x).
2. Line search. t = argmint>0f(x k − t∇2f(x)−1∇f(x))..
3. Update. x ≔ x + t∆x.
until stopping criterion is satisfied.

Second-order method
Levenberg-Marquardt method
Improvement of Gauss-newton method: ∆x = −(Jf TJf + λI)−1 Jf T
⚫ Stopping criterion usually of the form ∇f x 2 ≤ ε
⚫ Whenλ->0, LM method -> Gauss-newton method
⚫ Whenλ->∞, LM method -> Gradient descent method
given a starting point x ∈ dom f, start λ0 > 0 .
Repeat
1. ∆x = −(Jf TJf + λI)−1 Jf T.
2. Update. λ , the updating is controlled by the gain ratio
3. Update. x ≔ x + ∆x.
until stopping criterion is satisfied.

• Get a global plan, search at the beginning of the navigation,
or initialize as a straight line.
• Find a local path a local target by using the front-end.
• Generate a local trajectory by using the back-end.
• Track the trajectory within the execution horizon
• Exploration strategy
• Receding horizon re-planning ψp : planning horizon ψe : execution horizon
• Activated when outlier in mapping module blocks the way.
• Generate safe but short trajectories in nearby regions.
• Hover and observe.
Planning strategy

• Initialize as minimum snap trajectory
• Good smoothness.
• Collision may cost by overshoot. Unsafe initial value.
• Initialize as straight-line trajectory following the path
• Poor smoothness.
• Collision free. Safe initial value.
• Given collision-free initial trajectory, safety is achieved
by using a exponential penalty function on collision cost.
Penalty explosion
near obstacles
Planning strategy

• two-step optimization
• Optimize the trajectory with collision cost only.
• Re-allocate time and re-parametrize the trajectory.
• Optimize the objective with a smoothness term and
dynamical penalty term added.
Optimization strategy

Gradient-Based Online Safe Trajectory Generation for Quadrotor Flight in Complex Environments, Fei Gao et al.
Source code released at:
https://github.com/HKUST-Aerial-Robotics/grad_traj_optimization
A tool for local UAV trajectory optimization
Results

Case Study
42

Fast Planner
43

Kinodynamic path searching
+ B-Spline trajectory optimization
+ time adjustment
44
Framework

• Limitations of initial path
a) Suboptimality                                             b) Low clearance / high collision risk
only search in discretized control space some segments may be very close to obstacles
• Gradient-based trajectory optimization
• Improve smoothness
• Use Euclidean distance field (EDF) to improve clearance
B-Spline trajectory optimization

• Drawbacks of previous gradient-based methods:
• Expensive computation of collision cost
• Also so for dynamic feasibility costs
small      for accuracy            large
high complexity
B-Spline trajectory optimization
fcollision = න
T1
T2
c p t ds = න
T1
T2
c p t v t dt = ෍
k=0
(T2−T1)/δt
c p Tk | v t |δt
fvel = ෍
μ∈{x,y,z}
න
T1
T2
cv vμ t ds = ෍
μ∈{x,y,z}
cv vμ t aμ(t) dt
facc = ෍
μ∈{x,y,z}
න
T1
T2
ca aμ t ds = ෍
μ∈{x,y,z}
ca aμ t jμ(t) dt

• Solution: B-Spline trajectory representation
• Uniform B-Spline
• Advantages
a) Convex hull property: simplify safety & dynamic constraints
b) Continuity: no need of constraints at segments joints
1Q
2Q
3Q
4Q
5Q
6Q
7Q
0Q
Determined by its degree pb, time interval ∆t,
and a set of {Q0, Q1, ... , QN}.
Speed up optimization
B-Spline trajectory optimization
normalizet ∈ [ti, ti+1) s t = Τ(t − ti) ∆t
p s t =
1
s
s2
.
.
.
spb
T
Mpb+1
Qi−pb
Qi−pb+1
Qi−pb+2
.
.
.
Qi

• Convex hull property
• Simplify safety & dynamic constraints
48
1Q
2Q
3Q
4Q
5Q
x
y
6Q
7Q
0Q
0V
x
y
1V
2V
3V
4V
5V
6V
Each segment of a B-spline is by the corresponding convex hull of
control points (left), and so is the derivative (right).
Convex hulls are within feasible space
convex hull property
The whole trajectory is feasible!
B-Spline trajectory optimization

• Ensure safety by convex hull
49
Push control points away
from obstacles
Convex hulls are
pushed to safe space
The whole trajectory
is bounded in safe region
B-Spline trajectory optimization

• Problem formulation
• Smoothness - elastic band cost function
• Safety - potential function in EDF
• Dynamic feasibility
50
Solve this non-linear optimization by
the L-BFGS algorithm
B-Spline trajectory optimization
ftotal = λ1fs + λ2fc + λ3(fv + fa)
fs = ෍
i=pb−1
N−pb+1
Qi+1 − Qi
Fi+1,i
− Qi−1 − Qi
Fi−1,i
2
fc = ෍
i=pb
N−pb
Fc(d Qi )
Fc d Qi = ൝ d Qi − dthr 2 d Qi ≤ dthr 0 d Qi > dthr
fv = ෍
μ∈ x,y,z
෍
i=pb
N−pb
Fv Viμ , fa = ෍
μ∈ x,y,z
෍
i=pb−2
N−pb
Fa(Aiμ)
Fv vμ = ቐ vμ2 − vmax2 2 vμ2 > vmax2
0 vμ2 ≤ vmax2

• Comparisons
a) Faster convergence                                      b) Higher trajectory quality
Trajectories generated by the proposed (red) and previous [1] (blue)
method. Computation time for proposed method is 10 times shorter!
Results
Gradient-Based Online Safe Trajectory Generation for Quadrotor Flight in Complex Environments, Fei Gao et al.

Results

Homework
68

• In matlab, write a corridor-constrained piecewise Bezier curve generation.
• The conversion between Bezier to monomial polynomial is given.
• The corridor is pre-defined.
• Only position needs to be constrained.
• TA provides a video tutorial.
Homework

Homework

Thanks for Listening

<!-- course-full-migration:phyai:18-移动机器人运动规划新版-e4a51868 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 18-移动机器人运动规划新版 · MDP-BasedV3

MDP-Based Planning
Ph.D in Robotics, Perception and AI Lab.
The Chinese University of Hong Kong
朱德龙主讲人

1 Uncertainties in Planning
2 Planning with Uncertainties
3 Markov Decision Process
4 Minimax Cost Planning
5 Expected Cost Planning
6 Real Time Dynamic Programming
Outline
1/52 Deron The Chinese University of Hong Kong

Up until now, the planners are assumed no uncertainties with
• perfect action execution,
• full knowledge of states.
Deterministic graph search (left) and planning with perfect map and poses (right).
Uncertainties in Planning
2/52 Deron The Chinese University of Hong Kong

In real applications, both execution and state estimation are not perfect.
• Execution Uncertainties: slippage, rough terrain, wind, air-drag, control
errors, etc.
• State Estimation Uncertainties: senor noise, calibration error, imperfect
estimation, partial observability, etc.
Big dog with wheeled legs (left) and seek and hide game (right).
Uncertainties in Planning
3/52 Deron The Chinese University of Hong Kong

Uncertainties can be categorized into two classes from the perspective of robot,
which indicate how much information the robot can use.
Uncertainty Models
• Nondeterministic: the robot have no idea what type of uncertainties or
interference will be added to its behaviors.
• Probabilistic: the robot has an estimation about uncertainties by observing
and gathering statistics.
Uncertainties in Planning
4/52 Deron The Chinese University of Hong Kong

To formally describe this concept, we first introduce two decision makers to model
the generation of uncertainties, then the types of planning with uncertainties.
Decision Makers (Game Player)
• Robot is the primary decision maker that performs planning based on fully
known states and perfect execution.
• Nature adds uncertainties to the execution of plans made by the robot, which
is unpredictable to the robot.
Planning with Uncertainties
5/52 Deron The Chinese University of Hong Kong

Formalization-7.1: A Game Against Nature (Independent Game)
• A nonempty set U called the robot action space. Each u ∈ U is referred to as a
robot action.
• A nonempty set Θ called the nature action space. Each θ∈ Θ is referred to as a
nature action.
• A function L : U × Θ → R ∪{∞}, called the cost function, or the negative
reward function.
Planning with Uncertainties
6/52 Deron The Chinese University of Hong Kong

Formalization-7.2: Nature Knows the Robot Action (Dependent Game)
• A nonempty set U called the robot action space. Each u ∈ U is referred to as a
robot action.
• For each u ∈ U, a nonempty set Θ(u) called the nature action space.
• A function L : U × Θ → R ∪{∞}, called the cost function, or the negative
reward function.
What is the best decision for robot, given that it is engaged in a game with nature?
Planning with Uncertainties
7/52 Deron The Chinese University of Hong Kong

One-step Worst-Case Analysis
• Under Nondeterministic model, P(θ) in Independent Game and P(θ|uk) in
Dependent Game are unknown;
• Robot cannot predict the behavior of nature and images it spitefully chooses
actions that drive the cost as high as possible;
• Hence, it is reasonable to make decisions by assuming the worst.
u∗ = argmin
u∈U
{
max
θ∈Θ
{L(u,θ)}
}
(1)
Planning with Uncertainties
8/52 Deron The Chinese University of Hong Kong

One-step Expected-Case Analysis
• Under Probabilistic model, P(θ) in Independent Game and P(θ|uk) in Dependent
Game are known;
• It is assumed that the applied nature actions have been observed and nature
applies a randomized strategy in action selection.
• Hence, we optimize the average cost to be received.
u∗ = argmin
u∈U
{Eθ[L(u,θ)]} (2)
Planning with Uncertainties
9/52 Deron The Chinese University of Hong Kong

Formalization-7.2: Discrete Planning with Nature
1 A nonempty state space X with an initial state xs and a goal set XF ⊂ X.
2 For each state x ∈ X, a finite and nonempty robot action space U(x). For each
x ∈ X and u ∈ U(x), a finite and nonempty nature action space Θ(x, u).
1
2
1
3
1
1 X = {ss, s1, s2, s3, s4, sg}
2 XF = {sg}
3 U = {us, u1, u21, u24, u3, u4}
4 Θ = {θ0,θ1,θ2}
Planning with Uncertainties
10/52 Deron The Chinese University of Hong Kong

Formalization-7.2: Multi-Step Discrete Planning with Nature
3 A state transition function f (x, u,θ) for every x ∈ X, u ∈ U, and θ∈ Θ(x, u).
Xk+1 (xk, uk) = {xk+1 ∈ X |∃θk ∈ Θ (xk, uk) s.t. xk+1 = f (xk, uk,θk)}
P (xk+1|xk, uk) =
∑
θk
P (xk+1,θk|xk, uk) s.t. {θk|xk+1 = f (xk, uk,θk)} (3)
1
2
1
3
1
1 X(ss, us) = {f (ss, us,θ0)}
2 X(s1, u1) = {f (s1, u1,θ1), f (s1, u1,θ2)}
3 ss → us → s2 → u21 → s1 → u1| {z }
k
→ sg
|{z}
F=k+1
Planning with Uncertainties
11/52 Deron The Chinese University of Hong Kong

Formalization-7.2: Multi-Step Discrete Planning with Nature
4 A set of stages, each denoted by k, that begins at k = 1 and continues
indefinitely or ends at a maximum stage k = K + 1 = F.
1
2
1
3
1
1 X(ss, us) = {f (ss, us,θ0)}
2 X(s1, u1) = {f (s1, u1,θ1), f (s1, u1,θ2)}
3 ss → us → s2 → u21 → s1 → u1| {z }
k
→ sg
|{z}
F=k+1
Planning with Uncertainties
12/52 Deron The Chinese University of Hong Kong

Formalization-7.2: Multi-Step Discrete Planning with Nature
5 A stage-additive cost functional L. Let  ̃xF,  ̃uk,  ̃θK denote the history of states,
robot actions, and nature actions up to stage K:
̃xF = (x1, x2,..., xF) ,  ̃uk = (u1, u2,..., uk) ,  ̃θK = (θ1,θ2,...,θK) (4)
The cost functional is a metrics that evaluate all possible plans (or paths):
L
(
̃xF,  ̃uK,  ̃θK
)
=
K∑
k=1
l (xk, uk,θk) + lF (xF) ,
lF (xF) =
{ 0, if xF ∈ XG,
∞, otherwise.
(5)
Planning with Uncertainties
13/52 Deron The Chinese University of Hong Kong

Actually, (1-3) in Formalization-7.2 and the one-step cost l define a standard
Markov Decision Process (MDP)
A MDP is a 4-tuple (S, A, P, R) in learning field, or (X, U, P, L) in planning field:
• S or X is sate space,
• A or U is (robot) action space,
• P (xk+1|xk, uk) is state transition function under probabilistic model,
• which degenerates to a set Xk+1 (xk, uk) under nondeterministic model,
• R (xk, xk+1) is the immediate reward, or the negative one-step cost −l(xk, uk,θk),
after transitioning from xk to xk+1 due to u,θ.
The first difficulty of planning with uncertainties lies on properly formalizing our
problem with a MDP model.
Markov Decision Process
14/52 Deron The Chinese University of Hong Kong

A grid-based shortest path problem with interference from nature.
1 X = {(i, j) | 1 ≤ i, j ≤ 15}
2 U = {ustay, uright, uup, uleft, udown}.
3 Θ = {θ1,θ2}
f (xk+1, xk, uk) = N (xk + uk,σ(θ1,θ2))
4 Θ = {θ0 = [0, 0]t,θ1 = [0, 1]T,θ2 = [0,−1]T}
xk+1 = xk + uk + θk, k ∼{0, 1, 2}
5 l(xk, uk,θk) = ‖xk+1 − xk‖
Markov Decision Process
15/52 Deron The Chinese University of Hong Kong

Define a (feedback) plan:
• π : X → U.
Define a set of trajectories:
• H(π, xs) : induced by π and started from xs.
• (  ̃x,  ̃u,  ̃θ ) ∈H(π, xs) : a trajectory or an execution.
1
2
1
3
1
1 H(π1, ss) :
ss→us→s2→u21→s1→u1→sg
ss→us→s2→u21→s1→u1→s2→···
2 H(π2, ss) :
ss→us→s2→u24→s4→u4→s3→u3→sg
Markov Decision Process
16/52 Deron The Chinese University of Hong Kong

Define the cost for a specific plan π (rather than a trajectory):
• Gπ(xs): cost-to-goal.
1
2
1
3
1
1 worst-case analysis for nondeterministic
model:
Gπ (xs) = max
( ̃x, ̃u, ̃θ)∈H(π,xs)
{L( ̃x,  ̃u,  ̃θ)} (6)
2 expected-case analysis for probabilistic
model:
Gπ (xs) = EH(π,xs)[L( ̃x,  ̃u,  ̃θ)] (7)
Markov Decision Process
17/52 Deron The Chinese University of Hong Kong

1 Nondeterministic model
2 Worst-case analysis
3 Find an optimal plan π∗ such that
Gπ∗ (xs) = min π {Gπ(xs)} = min π { max H(π,xs) {L( ̃x,  ̃u,  ̃θ)}}. (8)
4 Directly solving the problem is difficult.
5 Construct optimal solution by Dynamic Programming.
• The recurrence between stage k and k + 1 of optimal plan.
Minimax Cost Planning
18/52 Deron The Chinese University of Hong Kong

1 The optimal cost-to-goal for final state F can be directly acquired G∗ F = lF (xF),
2 The costs of all optimal one-step plans from stage K to stage F = K + 1 is
G∗ K (xK) = min uK max θK {l (xK, uK,θK) + G∗ F ( f (xK, uK,θK ))} (9)
3 More generally, G∗ k can be computed once G∗ k+1 is given
G∗ k (xk) = min uk max θk [ min uk+1θk+1 ··· min uK max θK ( l (xk, uk,θk) +
K∑
i=k+1
l (xi, ui,θi) + lF (xF)) ] (10)
G∗ k (xk) = min uk max θk [ l (xk, uk,θk) + min uk+1θk+1 ··· min uK max θK (
K∑
i=k+1
l (xi, ui,θi) + lF (xF))
| {z }
G∗ k+1(xk+1)
] (11)
Minimax Cost Planning with Nondeterministic Model
19/52 Deron The Chinese University of Hong Kong

Hence, the dynamic programming recurrence for solving minimax cost plan is
G∗ k (xk) = min uk∈U(xk)
{
max
θk∈Θ(xk,uk)
{
l (xk, uk,θk) + G∗ k+1 (xk+1) }} (12)
1
2
1
3
1
1 suppose G∗ k+1(xk+1 = sg) = 0
2 G∗ k (xk = s3) = min{1 + 0}
3 G∗ k (xk = s1) =
min{max{2 + 0, 2 + inf}}
Minimax Cost Planning
20/52 Deron The Chinese University of Hong Kong

G(xF) ← 0; all other G values are infinite; OPEN = {xF}; CLOSED = ∅;
while xs is not expanded do
xk+1 ← remove x with the smallest G value from OPEN;
insert xk+1 to CLOSED;
for every xk /∈ CLOSED s.t. xk+1 ∈ Xk+1(xk, uk) do
if G(xk) > maxθk∈Θ(xk,uk) {l (xk, uk,θk) + G (xk+1)} then G(xk) = maxθk∈Θ(xk,uk) {l (xk, uk,θk) + G (xk+1)};
insert xk into OPEN;
end
end
end
Algorithm 1: Nondeterministic Dijkstra
Minimax Cost Planning
21/52 Deron The Chinese University of Hong Kong

G(xF) ← 0; all other G values are infinite; OPEN = {xF};
CLOSED = ∅;
while xs is not expanded do
xk+1 ← remove x with the smallest G value from
OPEN;
insert xk+1 to CLOSED;
for every xk /∈ CLOSED s.t. xk+1 ∈ Xk+1(xk, uk) do
if G(xk) > max θk {l (xk, uk,θk) + G (xk+1)} then
G(xk)← max θk {l (xk, uk,θk) + G (xk+1)};
insert xk into OPEN;
end
end
end
1
2
1
3
1
0
1 CLOSED = {}
2 OPEN = {sg}
3 next state to expand: sg
4 G(xk+1 = sg) = 0
Minimax Cost Planning
22/52 Deron The Chinese University of Hong Kong

G(xF) ← 0; all other G values are infinite; OPEN = {xF};
CLOSED = ∅;
while xs is not expanded do
xk+1 ← remove x with the smallest G value from
OPEN;
insert xk+1 to CLOSED;
for every xk /∈ CLOSED s.t. xk+1 ∈ Xk+1(xk, uk) do
if G(xk) > max θk {l (xk, uk,θk) + G (xk+1)} then
G(xk)← max θk {l (xk, uk,θk) + G (xk+1)};
insert xk into OPEN;
end
end
end
1
2
1
3
1
0
1
1 CLOSED = {sg}
2 G(xk = s3) = 1 + G(xk+1 = sg)
3 OPEN = {s3}
4 next state to expand: -
Minimax Cost Planning
23/52 Deron The Chinese University of Hong Kong

G(xF) ← 0; all other G values are infinite; OPEN = {xF};
CLOSED = ∅;
while xs is not expanded do
xk+1 ← remove x with the smallest G value from
OPEN;
insert xk+1 to CLOSED;
for every xk /∈ CLOSED s.t. xk+1 ∈ Xk+1(xk, uk) do
if G(xk) > max θk {l (xk, uk,θk) + G (xk+1)} then
G(xk)← max θk {l (xk, uk,θk) + G (xk+1)};
insert xk into OPEN;
end
end
end
1
2
1
3
1
0
1
1 CLOSED = {sg}
2 G(xk = s1) cannot be reduced
3 OPEN = {s3}
4 next state to expand: s3
Minimax Cost Planning
24/52 Deron The Chinese University of Hong Kong

G(xF) ← 0; all other G values are infinite; OPEN = {xF};
CLOSED = ∅;
while xs is not expanded do
xk+1 ← remove x with the smallest G value from
OPEN;
insert xk+1 to CLOSED;
for every xk /∈ CLOSED s.t. xk+1 ∈ Xk+1(xk, uk) do
if G(xk) > max θk {l (xk, uk,θk) + G (xk+1)} then
G(xk)← max θk {l (xk, uk,θk) + G (xk+1)};
insert xk into OPEN;
end
end
end
1
2
1
3
1
0
1
4
1 CLOSED = {sg, s3}
2 G(xk = s4) = 3 + G(xk+1 = s3)
3 OPEN = {s4}
4 next state to expand: s4
Minimax Cost Planning
25/52 Deron The Chinese University of Hong Kong

G(xF) ← 0; all other G values are infinite; OPEN = {xF};
CLOSED = ∅;
while xs is not expanded do
xk+1 ← remove x with the smallest G value from
OPEN;
insert xk+1 to CLOSED;
for every xk /∈ CLOSED s.t. xk+1 ∈ Xk+1(xk, uk) do
if G(xk) > max θk {l (xk, uk,θk) + G (xk+1)} then
G(xk)← max θk {l (xk, uk,θk) + G (xk+1)};
insert xk into OPEN;
end
end
end
1
2
1
3
1
0
1
4
5
1 CLOSED = {sg, s3, s4}
2 G(xk = s2) = 1 + G(xk+1 = s4)
3 OPEN = {s2}
4 next state to expand: s2
Minimax Cost Planning
26/52 Deron The Chinese University of Hong Kong

G(xF) ← 0; all other G values are infinite; OPEN = {xF};
CLOSED = ∅;
while xs is not expanded do
xk+1 ← remove x with the smallest G value from
OPEN;
insert xk+1 to CLOSED;
for every xk /∈ CLOSED s.t. xk+1 ∈ Xk+1(xk, uk) do
if G(xk) > max θk {l (xk, uk,θk) + G (xk+1)} then
G(xk)← max θk {l (xk, uk,θk) + G (xk+1)};
insert xk into OPEN;
end
end
end
1
2
1
3
1
0
1
4
5
7
1 CLOSED = {sg, s3, s4, s2}
2 G(xk = s1) = 2 + G(xk+1 = s2)
3 OPEN = {s1}
4 next state to expand: -
Minimax Cost Planning
27/52 Deron The Chinese University of Hong Kong

G(xF) ← 0; all other G values are infinite; OPEN = {xF};
CLOSED = ∅;
while xs is not expanded do
xk+1 ← remove x with the smallest G value from
OPEN;
insert xk+1 to CLOSED;
for every xk /∈ CLOSED s.t. xk+1 ∈ Xk+1(xk, uk) do
if G(xk) > max θk {l (xk, uk,θk) + G (xk+1)} then
G(xk)← max θk {l (xk, uk,θk) + G (xk+1)};
insert xk into OPEN;
end
end
end
1
2
1
3
1
0
1
4
5
7
6
1 CLOSED = {sg, s3, s4, s2}
2 G(xk = ss) = 1 + G(xk+1 = s2)
3 OPEN = {s1, ss}
4 next state to expand: ss
Minimax Cost Planning
28/52 Deron The Chinese University of Hong Kong

G(xF) ← 0; all other G values are infinite; OPEN = {xF};
CLOSED = ∅;
while xs is not expanded do
xk+1 ← remove x with the smallest G value from
OPEN;
insert xk+1 to CLOSED;
for every xk /∈ CLOSED s.t. xk+1 ∈ Xk+1(xk, uk) do
if G(xk) > max θk {l (xk, uk,θk) + G (xk+1)} then
G(xk)← max θk {l (xk, uk,θk) + G (xk+1)};
insert xk into OPEN;
end
end
end
5
2
1
3
1
0
1
2
3
3
2
1 How to improve the left algorithm
to A* ?
2 Can this algorithm deal with
failure cases ?
3 How to track the optimal plan π∗ ?
Minimax Cost Planning
29/52 Deron The Chinese University of Hong Kong

Pros/Cons of minimax cost planning
• robust to uncertainty
• overly pessimistic
• harder to compute than normal paths
• especially if nondeterministic Dijkstra or A* does not apply
• even if nondeterministic A* does apply, still more expensive than computing a
single path with A*. – Why ?
Minimax Cost Planning
30/52 Deron The Chinese University of Hong Kong

1 Probabilistic model
2 expected-case analysis
3 Find an optimal plan π∗ such that
Gπ∗ (xs) = min π {Gπ(xs)} = min π {EH(π,xs)[L( ̃x,  ̃u,  ̃θ)]}. (13)
4 Directly solving the problem is difficult.
5 Construct optimal solution by Dynamic Programming.
• The recurrence between stage k and k + 1 of optimal plan.
Expected Cost Planning
31/52 Deron The Chinese University of Hong Kong

1 The optimal cost-to-goal for final state F can be directly acquired G∗ F = lF (xF),
2 The costs of all optimal one-step plans from stage K to stage F = K + 1 is
G∗ K (xK) = min uK {EθK [l (xK, uK,θK) + G∗ F (f (xK, uK,θK))]} (14)
3 More generally, G∗ k can be computed once G∗ k+1 is given
G∗ k (xk) = min uk {Eθk [ min uk+1,...,uK {Eθk+1,...,θK [l (xk, uk,θk) +
K∑
i=k+1
l (xi, ui,θi) + lF (xF)]}]} (15)
G∗ k (xk) = min uk {Eθk [l (xk, uk,θk) + min uk+1,...,uK {Eθk+1,...,θK [
K∑
i=k+1
l (xi, ui,θi) + lF (xF)]}
| {z }
G∗ k+1(xk+1)
]} (16)
Expected Cost Planning
32/52 Deron The Chinese University of Hong Kong

Hence, the dynamic programming recurrence for solving expected cost plan is
G∗ k (xk) = min uk∈U(xk) { Eθk [ l (xk, uk,θk) + G∗ k+1 (xk+1) ]} , (17)
which has a special name called Bellman Optimality Equation.
1
2
1
3
1
1 suppose G∗ k+1(xk+1 = sg) = 0
2 suppose G∗ k+1(xk+1 = s2) = 2
3 G∗ k (xk = s1) =
min{(2 + 0) ∗ 0.9 + (2 + 2) ∗ 0.1}
Expected Cost Planning
33/52 Deron The Chinese University of Hong Kong

Hence, the dynamic programming recurrence for solving expected cost plan is
G∗ k (xk) = min uk∈U(xk) { Eθk [ l (xk, uk,θk) + G∗ k+1 (xk+1) ]} (18)
which has a special name called Bellman Optimality Equation.
1
2
1
3
1
1 suppose G∗ k+1(xk+1 = sg) = 0
2 suppose G∗ k+1(xk+1 = s2) = 2
3 how can we know G∗ k+1(xk+1 = s2) ?
Expected Cost Planning
34/52 Deron The Chinese University of Hong Kong

Initialize G values of all states to finite values;
while not converge do
for all the states x do
G(xF) = 0
Gk (xk) = min uk∈U(xk)
{
Eθk [l (xk, uk,θk) + Gk+1 (xk+1)]
}
| {z }
Bellman Update Equation
, xk ⁄= xF
end
end
Algorithm 2: Value Iteration (VI)
1 Optimal values is achieved by conducting value iteration.
• optimality is not related to iteration order.
• convergence speed depends on iteration order.
2 Bellman update equation is a method of achieving Bellman optimal equation.
Expected Cost Planning
35/52 Deron The Chinese University of Hong Kong

Initialize G values of all states to finite values;
while not converge do
for all the states x do
G(xF) = 0;
Gk (xk) =
minuk ∈U(xk ) {Eθk [l (xk, uk,θk) + Gk+1 (xk+1)]},
if xk ⁄= xF;
end
end
1
2
1
3
1
0
0
0
0
0
0 1 initialize all G value with zero.
2 iteration order:
s1 → s2 → s3 → s4 → ss
Expected Cost Planning
36/52 Deron The Chinese University of Hong Kong

Initialize G values of all states to finite values;
while not converge do
for all the states x do
G(xF) = 0;
Gk (xk) =
minuk ∈U(xk ) {Eθk [l (xk, uk,θk) + Gk+1 (xk+1)]},
if xk ⁄= xF;
end
end
1
2
1
3
1
0
0
0
0
0
2
1 G∗ k (xk = s1) =
min{(2 + 0) ∗ 0.9 + (2 + 0) ∗ 0.1}
Expected Cost Planning
37/52 Deron The Chinese University of Hong Kong

Initialize G values of all states to finite values;
while not converge do
for all the states x do
G(xF) = 0;
Gk (xk) =
minuk ∈U(xk ) {Eθk [l (xk, uk,θk) + Gk+1 (xk+1)]},
if xk ⁄= xF;
end
end
1
2
1
3
1
0
0
0
1
0
2
1 G∗ k (xk = s2) =
min{(1 + 0) ∗ 1.0, (2 + 2) ∗ 1.0}
Expected Cost Planning
38/52 Deron The Chinese University of Hong Kong

Initialize G values of all states to finite values;
while not converge do
for all the states x do
G(xF) = 0;
Gk (xk) =
minuk ∈U(xk ) {Eθk [l (xk, uk,θk) + Gk+1 (xk+1)]},
if xk ⁄= xF;
end
end
1
2
1
3
1
0
1
0
1
0
2
1 G∗ k (xk = s3) = min{(1 + 0) ∗ 1.0}
Expected Cost Planning
39/52 Deron The Chinese University of Hong Kong

Initialize G values of all states to finite values;
while not converge do
for all the states x do
G(xF) = 0;
Gk (xk) =
minuk ∈U(xk ) {Eθk [l (xk, uk,θk) + Gk+1 (xk+1)]},
if xk ⁄= xF;
end
end
1
2
1
3
1
0
1
0
1
4
2
1 G∗ k (xk = s4) = min{(3 + 1) ∗ 1.0}
Expected Cost Planning
40/52 Deron The Chinese University of Hong Kong

Initialize G values of all states to finite values;
while not converge do
for all the states x do
G(xF) = 0;
Gk (xk) =
minuk ∈U(xk ) {Eθk [l (xk, uk,θk) + Gk+1 (xk+1)]},
if xk ⁄= xF;
end
end
1
2
1
3
1
0
1
2
1
4
2
1 G∗ k (xk = ss) = min{(1 + 1) ∗ 1.0}
Expected Cost Planning
41/52 Deron The Chinese University of Hong Kong

Initialize G values of all states to finite values;
while not converge do
for all the states x do
G(xF) = 0;
Gk (xk) =
minuk ∈U(xk ) {Eθk [l (xk, uk,θk) + Gk+1 (xk+1)]},
if xk ⁄= xF;
end
end
1
2
1
3
1
0
1
5.1
4.1
4
2.1
1 after second iteration
Expected Cost Planning
42/52 Deron The Chinese University of Hong Kong

Initialize G values of all states to finite values;
while not converge do
for all the states x do
G(xF) = 0;
Gk (xk) =
minuk ∈U(xk ) {Eθk [l (xk, uk,θk) + Gk+1 (xk+1)]},
if xk ⁄= xF;
end
end
1
2
1
3
1
0
1
5.41
4.41
4
2.41
1 after third iteration
2 when will the algorithm converge ?
3 how to improve the left algorithm ?
4 how to prove the convergence ?
5 how to get the best plan π∗ ?
Expected Cost Planning
43/52 Deron The Chinese University of Hong Kong

Pros/Cons of expected cost planning
• probabilistic optimal
• reflect average performance
• a specific execution maybe not optimal
• require a distribution of uncertainties
• harder to compute than normal paths
• iterate over the entire map (states)
• affected by initialization and iteration order
Expected Cost Planning
44/52 Deron The Chinese University of Hong Kong

RTDP algorithm:
1 Initialize G values of all states to admissible values;
2 Follow greedy policy picking outcomes at random until goal is reached;
3 Backup all states visited on the way;
4 Reset to xs and repeat 2-4 until all states on the current greedy policy have
Bellman errors < ∆, where ∆(xk) = ‖G(xk) − G(xk+1)‖;
Advantages:
1 very efficient alternative to Value Iteration
2 does NOT compute values of all states
3 focuses computations on states that are relevant
Real Time Dynamic Programming
45/52 Deron The Chinese University of Hong Kong

1 Initialize G values of all states to admissible values;
2 Follow greedy policy picking outcomes at random
until goal is reached;
3 Backup all states visited on the way;
4 Reset to xs and repeat 2-4 until all states on the
current greedy policy have Bellman errors < ∆,
where ∆(xk) = ‖G(xk) − G(xk+1)‖;
1
2
1
3
1
0
1
3
2
2
1
• initial trajectory with a heuristic
Real Time Dynamic Programming
46/52 Deron The Chinese University of Hong Kong

1 Initialize G values of all states to admissible values;
2 Follow greedy policy picking outcomes at random
until goal is reached;
3 Backup all states visited on the way;
4 Reset to xs and repeat 2-4 until all states on the
current greedy policy have Bellman errors < ∆,
where ∆(xk) = ‖G(xk) − G(xk+1)‖;
1
2
1
3
1
0
1
4
3
2
2.2
• backup all states visited on the way
Real Time Dynamic Programming
47/52 Deron The Chinese University of Hong Kong

1 Initialize G values of all states to admissible values;
2 Follow greedy policy picking outcomes at random
until goal is reached;
3 Backup all states visited on the way;
4 Reset to xs and repeat 2-4 until all states on the
current greedy policy have Bellman errors < ∆,
where ∆(xk) = ‖G(xk) − G(xk+1)‖;
1
2
1
3
1
0
1
5.2
4.2
4
2.2
• greedy policy and backup all states
Real Time Dynamic Programming
48/52 Deron The Chinese University of Hong Kong

1 Initialize G values of all states to admissible values;
2 Follow greedy policy picking outcomes at random
until goal is reached;
3 Backup all states visited on the way;
4 Reset to xs and repeat 2-4 until all states on the
current greedy policy have Bellman errors < ∆,
where ∆(xk) = ‖G(xk) − G(xk+1)‖;
1
2
1
3
1
0
1
5.42
4.42
4
2.42
• greedy policy and backup all states
Real Time Dynamic Programming
49/52 Deron The Chinese University of Hong Kong

1 Initialize G values of all states to admissible values;
2 Follow greedy policy picking outcomes at random
until goal is reached;
3 Backup all states visited on the way;
4 Reset to xs and repeat 2-4 until all states on the
current greedy policy have Bellman errors < ∆,
where ∆(xk) = ‖G(xk) − G(xk+1)‖;
1
2
1
3
1
0
1
5.442
4.442
4
2.442
• greedy policy and backup all states
Real Time Dynamic Programming
50/52 Deron The Chinese University of Hong Kong

0 2 4 6 8 10 12
0
5
10
15
20
25
30
35
Grid Map
1 X = {(x, y) | 0 ≤ x ≤ 11, 0 ≤ y ≤ 34}
2 XI = {green grids}
XF = {yellow grids}
3 U = {( ̈x,  ̈y)| ̈x ∈{0,±1},  ̈y ∈{0,±1}}
4 Θ = {θ1,θ2}
• θ1: f (xk+1, xk, uk) = xk p1 = 0.1
• θ2: f (xk+1, xk, uk) = xk+1 p1 = 0.9
5 l(xk, xk,θk) = −1
6 Find an optimal plan from XI to XF
Real Time Dynamic Programming
51/52 Deron The Chinese University of Hong Kong

Thanks For Your Attention!
MDP-Based Planning
52/52 Deron The Chinese University of Hong Kong

<!-- course-full-migration:phyai:18-移动机器人运动规划新版-88d54b07 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 18-移动机器人运动规划新版 · 第8节模型预测控制在运动规划中的应用

Motion Planning
with Model
Predictive Control
新加坡国立大学 Research Fellow
主要研究方向为 Motion Planning 以及
Nonlinear Model Predictive Control
赖叔朋主讲人
1

目录
1. Introduction
2. Linear Model Predictive Control (MPC)
3. Non-linear MPC
4. Homework
2

Introduction: Model Predictive Control
• Model
• System model
• Problem model
• Prediction
• State space
• Input space
• Parameter space
• Control
• The process of choosing the best policy
3

Introduction: Model
4

Introduction: Parameter space
• Zero order hold (direct discretization)
• Polynomial
• B-spline
• Numerical mapping
• Jerk limited trajectory
• Neural network based method
5

Introduction: Optimization
Searching:
Graph search
Random sampling based search
Convex optimization:
Quadratic programming
Nonconvex optimization:
Sequential quadratic programming
Particle swarm optimization Nonconvex, nonlinear, discontinuous
6

Introduction: Control
SystemOptimization
User/Upper
level
Set
optimization
problem
u*
state: x
Measurement1. Set optimization problem.
2. Take in current state measurement
and finalize the optimization
problem.
3. Solve the optimization and get u*.
4. Apply u* for a short period of time.
Model uncertainty
Disturbance
7

Introduction: Tube based MPC
Nominal
SystemOptimization
User/
Upper
level Set
optimization
problem
u*
Nominal state
1. x* is called the “reference trajectory”.
2. Nominal system is just a mathematical
model.
3. Minimize the rate of solving the
optimization problem.
4. Leave the robust tracking problem to the
associate controller.
Model uncertainty
Disturbance
Associate
controller
Real
System
Measure
ment
Real state
x*
“Tube-Based MPC: a Contraction Theory Approach”
8

Introduction: Convenient sources
• Matlab MPC toolbox: https://www.mathworks.com/products/mpc.html
• μAO-MPC: http://ifatwww.et.uni-magdeburg.de/syst/muAO-MPC/
• Acado toolkit: https://acado.github.io/
• YANE: http://www.nonlinearmpc.com/
• Multi-Parametric Toolbox 3: https://www.mpt3.org/
9

Linear MPC: basics
Continuous model Discrete model
Time discretization
10

Discrete model
Linear Matrix form
Linear MPC: basics
Prediction model
11

Linear MPC: basics
Prediction model
12

Linear MPC: basics
Problem model:
Target 1: Zero position, zero velocity and zero acceleration.
Target 2: Smooth trajectory.
Optimization target 1:
Optimization target 2:
13

Linear MPC: basics
Optimization:
The overall optimization target:
Combine with
We have
14

15

w1=1
w2=1
w3=1
w4=1
w1=5
w2=1
w3=1
w4=1
w1=10
w2=1
w3=1
w4=1
w1=100
w2=1
w3=1
w4=1
16

Linear MPC: basics
Optimization problem
17

Linear MPC: hard constraints
Constraints
Matrix form:
Final form:
Less equal form:
18

Linear MPC: hard constraints
w1=1, w2=1, w3=1, w4=1 w1=10, w2=1, w3=1, w4=1 w1=100, w2=1, w3=1, w4=1
19

Linear MPC: soft constraints
20

Linear MPC: soft constraints
Add a penalty function to the optimization target
cost
v
21
M is just a large positive number

Linear MPC: soft constraints
22
Original constraints
Add the slack variable L
New optimization target
Set new programming variable as
Then all the H, F, A, b matrix shall be adjusted accordingly

Linear MPC: soft constraints
23
w1=10, w2=1, w3=1, w4=1, w5 = 1e4 w1=10, w2=1, w3=1, w4=1, w5 = 1e4

Linear MPC: soft constraints
24
• State constraints -> use soft constraints
• They are effected by measurement noise and disturbances
• Input constraints -> use hard constraints
• They can be varied arbitrarily, and their violation might harm the physical
system.

Linear MPC: limitation
25
• It usually requires a
linear model, or the
model can be
reasonably linearized
(adaptive MPC).
• Obstacle constraints are
usually non-convex by
nature.
Ax < b

Parameter space: Boundary constrained motion
primitives (BSCP)
26
• Polynomial parameter space
Parameter: a b c d Input: u
• Zero order hold parameter space
Parameter: J Input: u
Simulate
Simulate
State trajectory
State trajectory
Initial state
Initial state
• BSCP
Parameter:
Initial state
Desired final state
Input: u
Simulate
State trajectory
Solve boundary value problem (BVP)

• Not only limited jerk, but also limited acceleration and velocity.
• We will refer it as JLT later.
The jerk limited trajectory for a single axis
Parameter space: Jerk limited trajectory

Limit the velocity for safety
Inner loop constraints:
The limited body rate Ѡmax and
total thrust fmax
Single axis constraints: ​
The limited acceleration and jerk
Outer loop constraints: ​
The limited acceleration and jerk
Sufficient condition
Sufficient
condition
Decoupling
Final constraints: ​
The limited acceleration and jerk
Parameter space: Jerk limited trajectory

The traditional Time Optimal Control (TOC) or bang-bang control problem considers
The jerk limited trajectory problem considers a system characterized by
j
0 1 0 0
0 0 1 0
0 0 0 1
p p
v v u
a a
      
                         



with
Parameter space: Jerk limited trajectory

Problem:
From arbitrary state to a desired velocity.
Subject to:
An Example:
a
It is shown the trajectory consists of at most three segments with u = ± u_jmax and 0.
Parameter space: Jerk limited trajectory
On-Line Trajectory Generation in Robotic Systems

Smaller
area
Intuition on the solution: Covered area (acc) = Δ Velocity
Larger
area
Parameter space: Jerk limited trajectory

The Problem:
From arbitrary state to a desired point
subject to:
An Example:
a
Parameter space: Jerk limited trajectory

Intuition on the solution:
Covered area (vel) = Δ Position
Need
smaller
area
Need
larger
area
Determine
switching
moment
Determine
cruise
time
Parameter space: Jerk limited trajectory

For the trajectory to "converge" to a given line segment.
On the y and z axes:
• Set the position set-point to zero.
On the x axis:
• Set the position set-point to |P3 – P2|
Result:
• The trajectory converge to the desired
line-segment path.
Parameter space: Jerk limited trajectory

S
Online & incremental,
sample & throw
Parameter space: Jerk limited trajectory

§ An efficient algorithm to generate 3D
velocity, acceleration and jerk-limited
trajectory.
Constrained
optimizationOur
method
§ Instant reaction to changes
(environment/mission)
Parameter space: Jerk limited trajectory

Parameter space: Jerk limited trajectory

Parameter space: Jerk limited trajectory

Environment perception
Pixelized environment
● Occupancy map
○ Whether a pixel is occupied or not
● Cost map
○ The cost of stepping into certain pixel
○ The information on distance to nearest obstacle
JLT: Nonlinear-MPC

Environment perception
Sensor
● Laser scanner
Mapping procedure
1. Read sensor data
2. Update the occupancy map
a. Add in new obstacle
b. Clean LOS area
3. Perform EDT
4. Perform Cost assigning
JLT: Nonlinear-MPC

Two level guidance
Cut the problem into a series of TPBVP.
• Global planner
Provides a series of connected line segments
• Trajectory planner
Solve TPBVP for jerk limited trajectory.
The trajectory leads the vehicle towards the first sharp
turning point on line segment path.
It propose multiple trajectories for evaluator.
• Evaluator
Evaluate the quality of trajectories.
1. Event manager
Determines when to generate new trajectory.
Random sampled
target points
JLT: Nonlinear-MPC

Two level guidance
Cut the problem into a series of TPBVP.
• Global planner
Provides a series of connected line segments
• Trajectory planner
Solve TPBVP for jerk limited trajectory.
The trajectory leads the vehicle towards the first sharp
turning point on line segment path.
It propose multiple trajectories for evaluator.
• Evaluator
Evaluate the quality of trajectories.
1. Event manager
Determines when to generate new trajectory.
Random sampled
target points
JLT: Nonlinear-MPC

Evaluator
Check the quality of each trajectory
• Represent original trajectory using connected
line segments.
• Perform DDA marching to exam each pixel
covered by trajectory.
• Find the pixel with highest cost value.
• Evaluate the trajectory based on its time
duration and clearness.
JLT: Nonlinear-MPC

Event Manager
Determine when to use new trajectory
● Trajectory governor
○ Constantly monitoring whether the current
trajectory is safe.
● Event handler
○ Fire a replanning event if the current trajectory is
about to end
○ Fire emergency replanning event if the current
trajectory is unsafe
● Saving computational power and smoother flight
JLT: Nonlinear-MPC

45
Random sampled
target points
JLT: Nonlinear-MPC

46
Random sampled
target points
JLT: Nonlinear-MPC

47
Random sampled
target points
JLT: Nonlinear-MPC

48
Random sampled
target points
JLT: Nonlinear-MPC

49
Random sampled
target points
JLT: Nonlinear-MPC

50
JLT: Nonlinear-MPC

51
JLT: Nonlinear-MPC

52
JLT: Nonlinear-MPC

53
JLT: Nonlinear-MPC

54
Parameter space: General BSCP
A general BVP problem: Often requires a numerical optimization.
Some times can be solved through a
controller:

55
Parameter space: General BSCP
A general BVP problem: Often requires a numerical optimization.
Some times can be solved through a
controller:
Model Predictive Local Motion Planning With Boundary State Constrained Primitives

56
Parameter space: General BSCP
A general BVP problem:
Model Predictive Local Motion Planning With Boundary State Constrained Primitives

57
Parameter space: General BSCP

58
Parameter space: General BSCP
Network size and training details.

59
Parameter space: General BSCP
Approximated gradient

Parameter space: General BSCP
60
PSO: 10 particle, 10 iterations. VS Uniform sampling: 100 particles 1 iteration.

61
Parameter space: General BSCP
cost_to_goal(x), through method like Dijkstra.

62
Parameter space: General BSCP

Homework
63
Previously, we have discussed how to design a
quadratic programming based MPC to allow a single-
axis triple integrator to travel from an arbitrary state to
the centre of the state space, a.k.a with zero position,
velocity and acceleration.
Now please design a quadratic programming based
MPC to track conical spiral for a 3-axis triple integrator
(basically a quadrotor model).

Homework
64
H=20m
r=10m
W = 0.08 rad /s
V = -0.5m/s
D=8m

结语
感谢各位聆听
Thanks for Listening!
65

<!-- course-full-migration:phyai:18-移动机器人运动规划新版-6eaead29 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 18-移动机器人运动规划新版 · L3 sampling based path finding

Sampling-based
Path Finding
n Lecture 3
D. Eng. Candidate in Robotics
Zhejiang University
Speaker: Hongkai Ye
Acknowledgements: Slides based on a previous version, courtesy of Dr. Chaoqun Wang.

From Workspace to Configuration Space
l Robot transformed  into a point in configuration space.
l Paths transformed from swept volume into 1 dimensional curves.
Preliminaries
Figs from Jyh-Ming Lien

Sampling-based Planners (or Probabilistic Methods)
capture the connectivity of the solution space to bring a feasible or optimal solution
by constructing Trees or Graphs connected by discrete C-space samples sampled incrementally or in batch
in the continuous C-space without explicitly constructing it.
Their performance mostly depends on sampling-strategy, collision-checking, and neighbor-search.
Preliminaries
Animation from Wikipedia

Preliminaries
• Exploration
Acquires information about the topology of the search space, i.e., how subsets of the space are connected.
• Exploitation
Incrementally improves the solution by processing the available information computed by the exploration task.
Two Fundamental Tasks

• Probabilistic Completeness
A feasible solution will be found, if one exists, with probability one as the number of samples approaches
infinity.
• Asymptotical (Near) Optimality
The cost of the returned solution converges almost surely to the optimum as the number of samples
approaches infinity.
• Anytime
Quickly find a feasible but not necessarily optimal solution, then incrementally improve it over time.
Terminology

l PRM  1996  TRA
l RRT  1998
l RRT-connect  2000  ICRA
l Visibility PRM  2000
l PRM*  2011  IJRR
l RRG  2011  IJRR
l RRT*  2011  IJRR
l RRT*-Smart  2012  ICMA
l RRT#  2013  ICRA
l FMT*  2013  ISRR
l Informed-RRT*  2014  IROS
l RRTx  2014  WAFR  2015  IJRR
l BIT*  2015  ICRA
l LBT-RRT 2016 TRO
l SST*  2016  IJRR
l RABIT*  2016  ICRA
l DRRT 2017  RSS
l AIT*  2020  ICRA
l GuILD  2021  Arxiv
l EIT* 2022 IJRR
l ...
Brief History

1. Feasible path planning methods :
Probabilistic Road Map (PRM),
Rapidly-exploring Random Tree (RRT)
2. Optimal path planning methods:
RRT*
3. Accelerate convergence:
RRT#, Informed-RRT*, and GuILD
Content

Feasible Path Planning
Methods

What is PRM?
l Probe space connectivity in a graph structure;
l Fine coverage of free space;
l Divide planning into two phases:
Learning phase
Query phase
Start
Goal
Probabilistic Road Map

Learning phase:
Detect the C-space with random points and construct a graph
that represents the connectivity of the environment.
l Sample N points in C-space
l Delete points that are not collision-free
Probabilistic Road Map
Start
Goal

Probabilistic Road Map
Start
Goal
Learning phase:
Detect the C-space with random points and construct a graph
that represents the connectivity of the environment.
l Connect to nearest points and get collision-free segments.
l Delete segments that are not collision free.

Query phase:
Search on the road map to find a path from the start to the goal
(using Dijkstra’s algorithm or the A* algorithm).
l Road map is now similar with the grid map (or a simplified
grid map).
Probabilistic Road Map
Start
Goal

Learning phase Query phase
Probabilistic Road Map

Pros
l Can conduct multiple queries (static map).
Cons
l Build graph over state space but no particular focus on
generating a path.
Probabilistic Road Map
Start
Goal

Lazy collision-checking:
Check collisions only if necessary
Improving efficiency
Probabilistic Road Map
The collision-checking process is time-consuming, especially in
complex or high-dimensional environments.
Start
Goal

l Sample points and generate segments without considering
the collision (Lazy).
Probabilistic Road Map
Lazy collision-checking:
Improving efficiency
Start
Goal

l Sample points and generate segments without considering the
collision (Lazy).
l Find a path on the road map generated without collision-
checking.
Probabilistic Road Map
Lazy collision-checking:
Improving efficiency
Start
Goal

Probabilistic Road Map
l Sample points and generate segments without considering
the collision (Lazy).
l Find a path on the road map generated without collision-
checking.
l Delete the corresponding edges and nodes if the path is not
collision free.
Lazy collision-checking:
Improving efficiency
Start
Goal

Probabilistic Road Map
Start
Goal
l Sample points and generate segments without considering
the collision (Lazy).
l Find a path on the road map generated without collision-
checking.
l Delete the corresponding edges and nodes if the path is not
collision free.
l Restart path finding.
Lazy collision-checking:
Improving efficiency

Build up a tree from start to goal through generating “next states” in the tree by executing
random controls
Rapidly-exploring Random Trees

Sample a node Xrand in the free space
Rapidly-exploring Random Trees
x����

x����
x����
Find the nearest node Xnear in current tree
Rapidly-exploring Random Trees

x����
x��� x����
Grow a new node Xnew and path Ei from Xnear
Rapidly-exploring Random Trees

x���
x����
��
x����
Do not grow if collision
Rapidly-exploring Random Trees

Repeat sampling for n times until the tree reaches
the goal or goal region
Rapidly-exploring Random Trees

Rapidly-exploring Random Trees
https://github.com/ZJU-FAST-Lab/sampling-based-path-finding

Pros
l Easy to implement
l Aims to find a path from the start to the goal
l More target-oriented than PRM
Cons
l Not optimal solution
l Not efficient (leave room for improvement)
l Sample in the whole space
Rapidly-exploring Random Trees

Optimal Path Planning
Methods

Optimal Criterion
Dynamic Programming (DP) functional equation (discrete form)
�(�) represents for predecessors of �,
�(�, �) the cost of transition from state � to state �.
The DP functional equation
does not constitute an algorithm!

Optimal Criterion
Direct DP Methods
The cost-to-come value of each state can be determined by processing it only once.
• While computing the value of f(j), all the relevant values of f(i) must have already been computed
somehow.
• The graph must be acyclic.

Optimal Criterion
In motion planning, state graphs (or grids) are almost surely cyclic.
Each state can be in any level (step), and one can only access states by range queries or k-NN queries.
Sampling-based methods introduce some kinds of randomness in generating the implicit random
geometric graph (RGG) incrementally or in batch. It can still be viewed as graph-searching.
Direct DP Methods

• An improvement of RRT
• Asymptotically optimal (under conditions)
Rapidly-exploring Random Tree* (RRT*)
Red: RRT
Blue: RRT*
RRT:
RRT*:

x���
x����
Rapidly-exploring Random Tree* (RRT*)
*

x���
x����
x1
x2
Consider � nearing nodes
Rapidly-exploring Random Tree* (RRT*)
*

x���
x����
x1
x2
Consider history cost instead of only local
information
Rapidly-exploring Random Tree* (RRT*)
*

x���
x����
x1
x2
Consider history cost instead of only local
information
Rapidly-exploring Random Tree* (RRT*)
*

x���
x����
x1
x2
Rewire to improve local optimality
Rapidly-exploring Random Tree* (RRT*)
*

x���
x����
x1
x2
Rewire to improve local optimality
Rapidly-exploring Random Tree* (RRT*)
*

Rapidly-exploring Random Tree* (RRT*)
RRT: RRT*:
https://github.com/ZJU-FAST-Lab/sampling-based-path-finding

x���
x����
x1
x2
About the query range[1]
Rapidly-exploring Random Tree* (RRT*)
𝑟𝑎� = ��� �∙ 𝑙� 𝑟𝑎(�) 𝑟𝑎(�)
1
�
,�
To assure AO:
[1] Revised in Kiril Solovey et al., “Revisiting the Asymptotic Optimality of RRT*", ICRA, 2020
Empirically, for low dimensional planning, we can set a constant
range a bit larger than the steer distance.
� >  2 1+ 1 �
1
�
� ����� ��
1
�

x���
x����
x1
x2
Practical implementation
• Bias Sampling
Sample biasing toward the goal
• Sample Rejection
Reject samples with g + h > c*
• Branch-and-bound (Tree Pruning)
Prune the non-promising sub trees to reduce neighbor query cost.
• Graph Sparsify
Reject samples by resolution. Introduce near optimality.

x���
x����
x1
x2
Practical implementation
• Neighbor Query
k-nearest or range near; Approximate nearest neighbor;
Range tree for different dimension.
• Delay Collision Check
Sort the neighbours by potential cost-to-come values.
Check collisions in order and stop once a collision-free edge is found.
• Bi-directional search
• Conditional Rewire
Rewire Until the first solution is found.
• Data Re-use
Store the collision-checking results for ChooseParent and Rewire (only valid for symmetric cost).

Accelerate Convergence

RRT#
Flaws in the exploitation of RRT*
Over-exploitation
No need to “Rewire” non-promising vertexes.
root
goal

RRT#
root
goal
new
Flaws in the exploitation of RRT*
Over-exploitation
No need to “Rewire” non-promising vertexes.

RRT#
root
goal
new
Flaws in the exploitation of RRT*
Over-exploitation
No need to “Rewire” non-promising vertexes.

RRT#
root
goal
new
Flaws in the exploitation of RRT*
Over-exploitation
No need to “Rewire” non-promising vertexes.

RRT#
Under-exploitation
• “Rewire” only happens after a new node is add to the spanning tree and only works on its “Near”
nodes.
• It does not offer any guarantees that the interim path at any intermediate iteration is optimal.
root
goal
new
Flaws in the exploitation of RRT*
Over-exploitation
No need to “Rewire” non-promising vertexes.

RRT#
root
goal
new
Under-exploitation
• “Rewire” only happens after a new node is add to the spanning tree and only works on its “Near”
nodes.
• It does not offer any guarantees that the interim path at any intermediate iteration is optimal.
Flaws in the exploitation of RRT*
Over-exploitation
No need to “Rewire” non-promising vertexes.

RRT#
root
goal
new
Under-exploitation
• “Rewire” only happens after a new node is add to the spanning tree and only works on its “Near”
nodes.
• It does not offer any guarantees that the interim path at any intermediate iteration is optimal.
Flaws in the exploitation of RRT*
Over-exploitation
No need to “Rewire” non-promising vertexes.

RRT#
root
goal
Under-exploitation
• “Rewire” only happens after a new node is add to the spanning tree and only works on its “Near”
nodes.
• It does not offer any guarantees that the interim path at any intermediate iteration is optimal.
Flaws in the exploitation of RRT*
Over-exploitation
No need to “Rewire” non-promising vertexes.

RRT#
RRT#
RRT*
Red: RRT#
Blue: RRT*
• An improvement of RRT*
• Asymptotically optimal (under conditions)

RRT#
RRT#RRT*
https://github.com/ZJU-FAST-Lab/sampling-based-path-finding

Informed Sampling
Improve sampling efficiency

Informed Sampling
Informed sets:
estimates of the omniscient set
• Bounding boxes
• Path heuristics
• L2 heuristic

Informed Sampling
Direct Sampling in the L2 Informed set
vs
Reject sampling in the bounding rectangular

Informed Sampling
L2 Informed set

Informed Sampling
Cons: Can hardly apply to other cost except L2 norm cost (Euclidean distance).

Informed Sampling
RRT*
RRT#
L2-informed sampling
https://github.com/ZJU-FAST-Lab/sampling-based-path-finding
random uniform sampling

GuILD
Local Subsets (green):
Defined by
• A beacon node b;
• Its cost-to-come on the search tree g(b);
• The current best solution cost c(ξ).
Although the iteration may not have found a shorter path to the goal, new shorter paths to other vertices
in the search tree can immediately improve the sampling strategy.
Ill informed set cases
Guided Incremental Local Densification

GuILD
Sampling in the L2 Informed Set
vs
Sampling in the Local Subsets
Properties of Local Subsets
• LSs are subsets of the IS;
• The measure of LSs is upper-bounded by that
of the IS.
Guided Incremental Local Densification

GuILD
The Informed Set is unchanged. However, GuILD leverages the improved cost-to-come in the search tree to
update the Local Subsets.
The start-beacon set shrinks to further focus sampling, and the remaining slack between the beacon’s and
goal’s cost-to-comes is used to expand the beacon-target set.
There is a larger path length budget that can be expended between the beacon and target that could still
yield a shorter path overall.
Guided Incremental Local Densification

RRT*
RRT#
GuILD sampling
https://github.com/ZJU-FAST-Lab/sampling-based-path-finding
random uniform sampling
GuILD Guided Incremental Local Densification

Sampling Strategy
• Deterministic/Random;
• Batch/Incremental;
• Informed sampling;
• Learned sampling;
Hybirid Exploration-Exploitation Scheme
• Introduce local optimization.
Apply to Kinodynamic Systems
• The original purpose
Development Trend

• Open Motion Planning Library (OMPL) [1]
• Moveit with ROS [2]
• Fast-lab [3]
• ...
Libraries off-the-shelf
[1] https://ompl.kavrakilab.org/
[2] https://moveit.ros.org/
[3] https://github.com/ZJU-FAST-Lab/sampling-based-path-finding

1) Implement RRT in Matlab;
2) Implement RRT* in C++;
The framework is ready, only coding for ChooseParent
and Rewire are required.
Assignments
Expected result
Grading
Qualified: Finish 1)
Good: Finish 1) and 2)
Excellent: Implement Informed-RRT* based on 2)

• L. E. Kavraki, P. Svestka, J. -C. Latombe and M. H. Overmars, "Probabilistic roadmaps for path planning
in high-dimensional configuration spaces," in IEEE Transactions on Robotics and Automation, 1996
• S. M. LaValle and J. J. Kuffner, Jr., "Randomized Kinodynamic Planning," The International Journal of
Robotics Research, 2001
• S. Karaman and E. Frazzoli, "Sampling-Based Algorithms for Optimal Motion Planning," The
International Journal of Robotics Research, 2011
• Sniedovich, Moshe. "Dijkstra's algorithm revisited: the dynamic programming connexion." Control and
Cybernetics, 2006
• O. Arslan and P. Tsiotras, "Use of relaxation methods in sampling-based algorithms for optimal motion
planning," IEEE International Conference on Robotics and Automation, 2013
• J. D. Gammell, T. D. Barfoot and S. S. Srinivasa, "Informed Sampling for Asymptotically Optimal Path
Planning," in IEEE Transactions on Robotics, 2018
• Aditya Mandalika, Rosario Scalise, Brian Hou, Sanjiban Choudhury, Siddhartha S. Srinivasa, "Guided
Incremental Local Densification for Accelerated Sampling-based Motion Planning", in arXiv:2104.05037, 2021
Reference

Thanks for Listening!

<!-- course-full-migration:phyai:18-移动机器人运动规划新版-4656dea9 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 18-移动机器人运动规划新版 · L15-Optimization-Based Trajectory Planning

Optimization-Based
Trajectory Planning
n Lecture 5
Ph.D. Candidate in Robotics
Zhejiang University
Zhepei
Wang
主讲人

Preliminaries

Global Methods: Exploration and Exploitation
Global and local methods
Local Methods: Deterministic Optimization

Global Methods: Sampling + Graph Search
Global and local methods
RRT*PRM*
JPSA*
CHOMP DDP/iLQR
Flatness MPC/NMPC
PRM*/RRT*: https://ompl.kavrakilab.org/
A*: https://github.com/qiao/PathFinding.js/
JPS: https://github.com/KumarRobotics/jps3d
CHOMP: https://github.com/ros-planning/moveit
DDP/iLQR: https://github.com/anassinator/ilqr
MPC/NMPC: https://www.embotech.com/products/forcespro/overview/
Flatness: https://github.com/ZJU-FAST-Lab/GCOPTER
Local Methods: Deterministic Optimization

Some works try to combine both, but still inherit most disadvantages.
Global and local methods
Global Methods Local Methods
Pros
• Global optimality
• Handling environmental complexity
• Portable
• Zero-order Information
• Local optimality
• Handling dynamics complexity
• Fast in high-dimensional space
• Promising convergence rate
Cons
• Slow in high-dimensional space
• Inconvenient to incorporate dynamics
• Poor convergence rate
• More involved
• High-order information
• Shallow local minima

Bry et al., Aggressive flight of fixed-wing and quadrotor aircraft in dense indoor environments, IJRR 2015.
Gao et al., Gradient-based online safe trajectory generation for quadrotor flight in complex environments, IROS 2017.
Zhou et al., Ego-planner: An esdf-free gradient-based local planner for quadrotors. RAL 2020.
Wang et al., Generating Large-Scale Trajectories Efficiently using Double Descriptions of Polynomials, ICRA 2021.
Global and local methods are often deployed in a decoupled way (front end + back end).
Global and local methods

Trajectory Planning

What are trajectories?
Are smooth curves trajectories?
Are trajectories always smooth?
Can nonsmooth paths be trajectories?
Briefly: Trajectories are time-parameterized paths.
Trajectories consist of spatial and temporal profiles.
What are trajectories

What are trajectories
A trajectory maps time to
configuration space, state-input space, flat space, and so on.
Position
Position
Velocity
Yaw
Position
Yaw
Position
Velocity
Attitude
Angular

• Smoothness in trajectory planning is not a geometrical concept.
• A variety of high-quality trajectories have non-smooth shapes.
A smooth trajectories should at least:
1. satisfy differential constraints of dynamics,
2. minimize an energy functional of state x and input u.
What does it mean by smoothness

1. If we have the front-end (path finding?), why back-end optimization necessary?
2. If the front-end is kinodynamic feasible, why back-end optimization necessary?
Energy efficiency,
Time efficiency,
Actuator limits,
Mission requirements,
...
Why trajectory optimization

Differential Flatness

Differential flatness
Consider a dynamical system with
The system is differentially flat, if there exists              which can be determined by the state              and
finite derivatives of
is called the flat output, whose finite derivatives can uniquely determine all state and input:
Differential flatness eliminates differential constraints.

Multicopter dynamics and differential flatness
Quadcopters with aligned propellers
Hexacopters with aligned propellers
Multicopters subject to linear drag
Multicopters with tilted propellers s.t. rank conditions
Mellinger et al., Minimum Snap Trajectory Generation and Control for Quadrotors, ICRA 2011.
Faessler et al., Differential Flatness of Quadrotor Dynamics Subject to Rotor Drag for Accurate Tracking of High-Speed Trajectories, RAL 2017.
Ferrin et al., Differential Flatness Based Control of a Rotorcraft For Aggressive Maneuvers. IROS 2011.
Mu et al., Trajectory Generation for Underactuated Multirotor Vehicles with Tilted Propellers via a Flatness-based Method, AIM 2019.
Watterson et al., Control of Quadrotors Using the Hopf Fibration on SO(3), ISRR 2017.

Multicopter dynamics and differential flatness
Drag-free dynamics is low-fidelity. Yaw defined by Euler/Proj. is cursed with singularity.
1
2
3
4
5
6
1. Yaw defined by Z-X-Y Euler angle without drag.
2. Yaw defined by Z-Y-X Euler angle without drag. (Mellinger ICRA 2011, error fixed in Faessler RAL 2017)
3. Yaw defined by body X axis projection without drag.
4. Yaw defined in 3 with linear drag. (Faessler RAL 2017)
5. Yaw defined by Hopf fibration. (Watterson ISRR 2017)
6. SE(3) controller singularity. (Lee CDC 2010)
Lee et al., Geometric tracking control of a quadrotor UAV on SE(3), CDC 2010
Differentially flat multicopter dynamics should involve drag but reduce singularity.

Multicopter dynamics and differential flatness
Multicopter State
position, velocity, attitude, body rate
Multicopter Control Input (After Input Mapping)
collective thrust, torque
Multicopter Nonlinear Dynamics
vehicle mass
drag force coefficients
unit vector
gravitational acceleration
user-defined nonlinear term
user-defined torque induced body rate
moment of inertia
user-defined torque induced velocity
Multicopter Flat Output
position, yaw heading
Wang et al., Robust Trajectory Planning for Spatial-Temporal Multi-Drone Coordination in Large Scenes, arXiv 2109.08403

Multicopter dynamics and differential flatness
Flatness Transformation?
Obviously, we have
Dot product the Newton equation by � and � axes of the body frame:
These yield

Multicopter dynamics and differential flatness
What does it mean?
Geometrically, we have
Since the thrust force and body � axis share the same direction,
Dot product the Newton equation by � axis of the body frame:
We obtain

Multicopter dynamics and differential flatness
Now that the yaw heading and body � axis are both known, the yaw rotation
quaternion is
The tilt rotation quaternion is
The tilt rotation has no component for inertial � axis , since it is decomposed using Hopf fibration. The
attitude quaternion of vehicle is thus
Expanding it yields
Thus the attitude rotation matrix is uniquely determined,
Quaternion product, inverse, and rotation matrix formula are detailed by Vince.
Vince, Quaternions for Computer Graphics, Springer 2011.

Multicopter dynamics and differential flatness
Now the rotation is known.
This implies
Equivalently,
Substituting the tilt rotation quaternion and yaw rotation quaternion gives
Differentiate body � axis gives
Now we have expressed the body rate using finite derivatives of the flat output.

Multicopter dynamics and differential flatness
Now all states and inputs are known except the torque.
We trivially differentiate the body rate to get its expression using
Consequently,
Finally, we have finished the derivation of flatness transformation.
Planning flat-output trajectories with high-order continuity suffices for the dynamics.

Flatness-based planning-control loop
Position
Controlle
r
Attitude
Controlle
r����
����
����
����
�2,�3,�4
�,� �,��, �,��,�,��
��, ��, ����Trajectory
planner
��
��
��
�1
Nonlinear Dynamics and Flatness Transformation in Feedback and Feedforward Control

Parameterize flat output via splines
Flat output
A trajectory in the flat-output space
Advantages for parameterizing flat-output trajectory via splines
• Easy determination of smoothness criterion
• Easy and closed-form calculation of derivatives
• Decoupled trajectory generation in three dimensions
• High numerical stability

Trajectory Optimization

General problem formulation
General but hard

General problem formulation
Derivative(s) Translation Rotation Thrust
1 Velocity
2 Acceleration Rotation
3 Jerk Angular Velocity Thrust
4 Snap Angular Acceleration Differential Thrust
Explicitly minimize certain derivatives in the space of flat outputs:
• Min jerk: minimize angular velocity, good for visual tracking
• Min snap: minimize differential thrust, saves energy

Unconstrained Case

Unconstrained case
...
0P
1P
2P
2NP 
1NP 
NP
1T 2T 1NT  NT
Wang et al., Geometrically Constrained Trajectory Optimization for Multicopters, TRO 2022
Boundary value:
Intermediate value:

Unconstrained Case: BVP

Boundary value problem (BVP)
The boundary value problem (BVP) is often adopted
by motion primitive based planners:
Motion primitives by Mueller et al. for ball catching.
Boundary value
Only boundary conditions are considered here.
Wang et al., Geometrically Constrained Trajectory Optimization for Multicopters, TRO 2022
Our optimality conditions show the solution is
a 5 degree polynomial when � = 3 (minimum jerk)
a 7 degree polynomial when � = 4 (minimum snap)

Smooth 1D trajectory via BVP
Design a trajectory � �  such that:
� 0 = �
� � = �
Order of continuity ensured by parametrization
Boundary condition
Continuity criteria

Smooth 1D trajectory via BVP
5�h order polynomial trajectory:
Boundary conditions
Solve:
Position Velocity Acceleration
�  =  0 � 0 0
�  =  � � 0 0
Trajectory parametrization
No intermediate condition
� = 0
� = �

Smooth multi-segment trajectory via BVPs
Generate each 5�h order polynomial independently:
Boundary conditions
Solve:
Position Velocity Acceleration
�  =  0 � �0 0
�  =  � � �� 0

Smooth multi-segment trajectory via BVPs
• Smooth the corners of straight line segments.
• Preferred constant velocity motion at �.
• Preferred zero acceleration.
• Requires special handling of  short segments.
Intermediate
conditions

Explicit solution to the BVP
The coefficients and boundary conditions satisfy
in which
The explicit solution of coefficients given boundaries
are
in which
This BVP has an explicit solution.
Remember the solution is always a 2s-1 degree polynomial.
Wang et al., Generating Large-Scale Trajectories Efficiently using Double Descriptions of Polynomials, ICRA 2021

Smooth multi-segment trajectory in 3D
• Boundary condition: start, goal positions (orientations)
• Intermediate condition: waypoint positions (orientations)
• Waypoints can be found by path planning (A*, RRT*, etc)
• Introduced in previous 3 lectures
• Smoothness criterion
• Generally translates into minimizing rate of change of “input”

Motion primitive via BVPs
Checking after generating a lot of primitives.
Motion primitives by Mueller et al. for ball catching.
Boundary value

How to check feasibility of primitives
Continuous-time constraint for
1.Maximum velocity
rate.
4.Safe flight Corridor
(Polyhedron/Ball-Shape).
How to know whether the constraint is satisfied all the
time?
Continuous-time feasibility checkers!
(crucial to sampling based kinodynamic planning)
2.Maximum\
minimum thrust.
3.Geometric obstacles.

How to check feasibility of primitives
Discrete time sampling Recursive Bound Checker [1] Extreme Value Checker [2]
Pros • Flexibility • Efficiency • Stability
Cons
•  False negative under low resolution.
•   Slow under high resolution.
• Only for thrust/acc/vel of degree 5
• Resolution dependent
• Indeterminate cases
• Numerical iterations are slow.
• Only for thrust/acc/vel of degree 5
[1] Mueller et al., A Computationally Efficient Motion Primitive for Quadrocopter Trajectory Generation, TRO 2015
[2] Burri et al., Real-Time Visual-Inertial Mapping, Re-localization and Planning Onboard MAVs in Unknown Environments, IROS 2015

How to check feasibility of primitives
The trajectory piece is feasible iff no intersection point!
is a univariate polynomial of t. Counting root number of a poly? Sturm Theorem!
Sturm Sequence
Pure algebraic operations, Rem means the remainder of Euclidean division
Wang et al., Alternating Minimization Based Trajectory Generation for Quadrotor Aggressive Flight, RAL 2020

How to check feasibility of primitives
Sturm Sequence
Example:
� � =−� �−1  �−3  �−6 = 18�−27�2+10�3−�4,
�0 � = � � ,
�1 � = 18−54�+30�2−4�3,
�2 � =−11.25+20.25�−5.25�2,
�3 � = 13.2245−10.7755�,
�4 � =−5.69473.
� =−1, the sequence is −56.00, 106.00, −36.75, 24.00, −5.69.
sign variation number =  4
� = 7, the sequence is −168.00 −262.00, −126.75, −62.20, −
5.69.
sign variation number = 0
4−0 = 4 roots in the interval  −1, 7
Pure algebraic operations
Wang et al., Alternating Minimization Based Trajectory Generation for Quadrotor Aggressive Flight, RAL 2020

How to check feasibility of primitives
Performance on maximum velocity norm constraint.
The Proposed One: Fastest! Stable! Flexible! Reliable!
Previous methodology is easily extended to various constraints with convex
decompositions.

Unconstrained Case: BIVP

• Multi-segment minimum snap trajectory
Multi-segment with intermediate values

Boundary-intermediate value problem (BIVP)
Boundary value:
Intermediate value:
The boundary-intermediate value problem (BIVP) is often adopted by waypoint-based planners:
Our optimality conditions show the solution with waypoint-only intermediate conditions is
a spline with piece-wise 5 degree polynomials
with continuous snap when s=3 (minimum jerk trajectory)
a spline with piece-wise 7 degree polynomials
with continuous pop when s=4 (minimum snap trajectory)
Wang et al., Geometrically Constrained Trajectory Optimization for Multicopters, TRO 2022

Boundary-intermediate value problem (BIVP)
The solution of BIVP with waypoint-only intermediate conditions is
1. a spline with piece-wise 5 degree polynomials with continuous snap when s=3 (minimum jerk trajectory)
2. a spline with piece-wise 7 degree polynomials with continuous pop when s=4 (minimum snap trajectory)
Direct constructing the optimal solution is far easier and more efficient than implicit or explicit optimization.
The result is same as one obtained through QP formulation(Mellinger ICRA 2011 and Bry IJRR 2015).
Mellinger et al., Minimum Snap Trajectory Generation and Control for Quadrotors, ICRA 2011.
Bry et al., Aggressive flight of fixed-wing and quadrotor aircraft in dense indoor environments, IJRR 2015.

Spline trajectory generation via BIVP
Formulation:
� � =
�1 � =
�=0
�
�1,���
�2 � =
�=0
�
�2,���
�0 ≤ � ≤ �1
⋮
�1 ≤ � ≤ �2
⋮
�� � =
�=0
�
��,���       ⋮ ��−1 ≤ � ≤ ��
• Each segment is a polynomial.
• Fix the order as 2s-1.
• Time durations for each segment must be known!

Spline trajectory generation via BIVP
Linear conditions:
• Derivative constraints:
��  �  ��−1 = �0,   �  �
��  �  �� = ��,   �  � • Continuity constraints:     ��  �  �� = ��+1  �  ��
...
...
0P
1P
2P
2NP 
1NP 
NP 1R t  2R t  1NR t
 NR t
1T 2T 1NT  NT

Spline trajectory generation via BIVP
Note different timeline
0 �0,0 �1,0 �2, 0 ����−1,0⋯
Many relative timeline
Numerical stable
Implementation, homework
0 �0 �1 �2 ����−1⋯
One common timeline
Mathematical clear
Problem formulation, lecture slides

Spline trajectory generation via BIVP
Finally you will obtain a linear equation system,
Our optimality conditions guarantee M is always nonsingular as long as all piece durations are positive.
M is a banded matrix, thus solving the relevant system only costs linear time.

Spline trajectory generation via BIVP
• Final trajectory
Ask: how to get these waypoints?

Hierarchical approach via BIVP
• path planning + trajectory generation
• Low complexity solution
• Path planning can be more efficient since it’s in a much lower dimension state space.
We already know how to fit the
polynomial for given waypoints
Then how to get these collision-free
waypoints?   the role of path planning

Safety issue in hierarchical approach
Ask: How to Ensure Collision-Free Trajectories?

Hierarchical approach via iterative BIVPs
• The initial path is collision-free.
• We can approach the trajectory to the path iteratively.
• This is done by adding intermediate waypoints

Hierarchical approach: RRT* + BIVPs
Bry IJRR 2015 adopted the unconstrained QP formulation.
A much better performance can be achieved if you direct
construct the optimal trajectory according to our course.

Hierarchical approach: RRT* + BIVPs

Constrained Case

Constrained Trajectory Optimization
General but hard:
• Optimal parameterization is unknown.
• Space-time profile involves many DoFs.
• Dynamic feasibility can be non-convex.
• Safety region produces high complexity.
Possible simplification:
• Prescribe the parameterization? Polynomial spline.
• Only optimize spatial profile? Fixed time allocation.
• Simplify dynamic feasibility? Norm constraints.
• Convexify safety constraint? Locally convex region.

Constrained Case:
Convex Simplification

Convex formulation
Quadratic Objective with Linear Constraints
Liu et al., Planning Dynamically Feasible Trajectories for Quadrotors Using Safe Flight Corridors in 3-D Complex Environments, RAL 2017

Cost functional
• Cost function for one polynomial segment:
� � =
�
����
⟹ � 4  � =
�≥4
� �−1  �−2  �−3 ��−4��
⟹  � 4  �  2 =
�≥4, �≥4
� �−1  �−2  �−3 � �−1  �−2  �−3 ��+�−8����
⟹ � � =
��−1
��
�4 �  2 �� =
�≥4, �≥4
� �−1  �−2  �−3 � �−1  �−2  �−3
�+�−7  �� �+�−7−��−1 �+�−7 ����
⟹ � � =
��−1
��
�4 �  2 ��
=
⋮
��
⋮
�
⋮
⋯ � �−1  �−2  �−3 � �−1  �−2  �−3 �+�−7 ��+�−7 ⋯
⋮
⋮
��
⋮
⟹ �� � = �� �����
Minimize this!

• Derivative constraint for one polynomial segment
• Also models waypoint constraint (0�h order derivative)
��  �  �� = ��  �
⇒
�≥�
�!
�−� !�� �−���,� = ��, �  �
⇒  ⋯ �!  �−� !�� �−� ⋯  ⋮ ��,  �
⋮
= ��, �  �
⇒
⋯ �!  �−� !��−1 �−� ⋯
⋯ �!  �−� !�� �−� ⋯
⋮
��, �
⋮
=
�0,�  �
��,�  �
⇒ ���� = ��
Equality constraints
� � = �5�5+�4�4+�3�3+�2�2+�1�+�0
� 0 =  ⋯, � � =  ⋯
� 0 =  ⋯,� � =  ⋯
� 0 =  ⋯,� � =  ⋯
⋮
�0 =  ⋯,  �5�5+�4�4+�3�3+�2�2+�1�+�0
=  ⋯
[�5, �4,�3,�2,�,1]
�5
�4
�3
�2
�1
�0
=  ⋯

• Continuity constraint between two segments:
• Ensures continuity between trajectory segments when no
specific derivatives are given
��  �  �� = ��+1  �  ��
⇒
�≥�
�!
�−� !�� �−���,�−
�≥�
�!
�−� !�� �−���+1,� = 0
⇒  ⋯ �!  �−� !�� �−� ⋯ − �!  �−� !�� �−� ⋯
⋮��,�
⋮
��+1,�
⋮
= 0
⇒  ��  −��+1  �� ��+1  = 0
Equality constraints

64
Convex function and convex set
Convex function
Convex set
Courtesy: Convex Optimization, Daniel Palomar, HKUST
• A function �: �� ⟶ � is said to be convex if the domain, dom �,
is convex and for any �,� ∈ dom � and 0 ≤  � ≤ 1,
� ��+ 1−� � ≤ �� � + 1−� � �
• A set � ∈ �� is said to be convex if the line segment
between any two points is in the set: for any �,� ∈ � and
0 ≤  � ≤ 1,
��+ 1−� � ∈ �.
• � is strictly convex if the inequality is strict for 0 <  � < 1.
• � is concave if −� is convex.

Convex optimization
• Optimization problem in standard form
� ∈ �� is the optimization variable
�0: �� → � is the objective function
��: �� → �, � = 1,...,� are inequality constraint
functions
h�: �� → �, � = 1,...,� are equality constraint
functions
• Convex optimization problem in standard form:
• Local and goal optima: any locally optimal point of a convex
problem is globally optimal.
• Most problems are not convex when formulated.
• Reformulating a problem in convex form is an art, there is no
systematic way.
minimize
�
�0 �
subject to      �� � ≤ 0        � = 1,...,�
h� � = 0        � = 1,...,�
minimize
�
�0 �
subject to      �� � ≤ 0        � = 1,...,�
A� = �
where �0,�1,...,�� are convex and equality constraints are affine.

Disciplined convex optimization programs
Linear Programming (LP) Quadratic Programming (QP)
minimize
�
���+�
subject to      �� ≤ h
�� = �
minimize
�
1 2 ����+���+�
subject to      �� ≤ h
�� = �
Quadratically Constrained QP (QCQP) Second-Order Cone Programming (SOCP)
minimize
�
1 2 ���0�+�0 ��+�0
subject to       1 2 �����+�� ��+�� ≤ 0   � = 1,...,�
�� = �
minimize
�
���
subject to       ���+�� ≤ �� ��+��  � = 1,...,�
�� = �
• Convex problem: affine objective and constraint functions. • Convex problem (assuming � ∈ �� ≥ 0): convex      quadratic objective and affine constraint functions.
• Convex problem (assuming �� ∈ �� ≥ 0): convex quadratic
objective and constraint functions.
• Convex problem: linear objective and second-order
cone constraints
• For �� row vector, it reduces to an LP.
• For �� = 0, it reduces to a QCQP.
• More general than QCQP and LP.

Solve a convex trajectory generation program
• Your target is to formulate a trajectory generation problem into
Disciplined convex optimization programs in P.41.
• Many off-the-shelf can help you solve them.
• Choose a proper solver according to your requirement.
http://cvxr.com/cvx/
CVX
https://www.mosek.com/
Mosek
http://pages.cs.wisc.edu/~swright/ooqp/
OOQP
https://www.gnu.org/software/glpk/
GLPK
Matlab wrapper. Let you write down the
convex program like mathematical
equations, then call other solvers to solve
the problem.
Very robust convex solvers, can solve almost all
kinds of convex programs. Can apply free academic
license. Only library available (x86).
Very fast, robust QP solver. Open sourced. Very fast, robust LP solver. Open sourced.

Normalization
• Time normalization
• Some very small time durations may break the generation entirely.
• Scale short time durations to a normal number (1.0).
• Or adding scale factor to all piece of the curve.
• Problem scale (spatial) normalization
• If the problem is underlying for large-scale scene.
• Such as waypoints with �  =  100.0 �
• Consider solve a tiny problem (a sandbox), and re-scale the solution back.
� � =
�=0
�
�1,� �−�0 �1−�0  �
�=0
�
�2,� �−�1 �2−�1  �
�0 ≤ � ≤ �1
⋮
�1 ≤ � ≤ �2
⋮
�=0
�
��,� �−��−1 ��−��−1  �       ⋮ ��−1 ≤ � ≤ ��
These two operations highly increase the numerical stability in practice.
Use relative timeline!

69
Experimental validation

Step 2. search a flight corridor
Step 3. inflate flight corridorStep 4. generate dynamically-feasible
trajectories that fits entirely within the
flight corridor
Step 1. detect obstacles
Trajectory with Guaranteed Obstacle Avoidance

• Instant linear  constraints:
⎯ Start, goal state constraint (�� = �)
⎯ Transition point constraint (�� = �,�� ≤ �)
⎯ Continuity constraint(��� = ���+�)
• Interval linear constraints:
⎯ Boundary constraint (� � � ≤ �,∀� ∈ [��,��])
⎯ Dynamic constraint (� � � ≤ �,∀� ∈ [��,��])
o Velocity constraints
o Acceleration constraints
Trajectory with Guaranteed Obstacle Avoidance

• Iteratively check extremum and add extra constraints.
�� �
�
• Iterative solving is time consuming.
• If strictly no feasible solution meets all constraints.
We have to run 10 iterations to determine the
status of the solution ?
• Adding numerous constraints at discrete time ticks.
• Always generates over-conservative trajectories.
• Too many constraints, the computational burden
is high.
A hybrid method for online trajectory planning of mobile robots in cluttered environments, L Campos-Macías, RAL 2017
Online generation of collision-free trajectories for quadrotor flight in unknown cluttered environments, J. Chen, ICRA 2016
How to make constraints globally activated

73
Solution 1

Solution 2

• Piecewise trajectory depends on a piecewise time allocation.
• Time allocation significantly affect the final trajectory.
• How to get a proper time allocation?
Issues of simplification

t
v • Looks stupid for one piece.
• Works fine in corridor based trajectory generation.
• Overlapping regions in corridor provides large auto-adjustment space.
Issues of simplification

Constrained Case:
Spatial-Temporal Deformation
(Brief)

Spatial-temporal deformation
https://github.com/ZJU-FAST-Lab/GCOPTER

Performance
How good is the spatial-temporal deformation?
Benchmarks with 7 classical or SOTA methods!
Gao F, Wang L, Zhou B, Zhou X, Pan J and Shen S (2020) Teach-Repeat-Replan: A complete and robust system for aggressive flight in complex environments. IEEE Transactions on Robotics 36(5): 1526–1545.
Deits R and Tedrake R (2015b) Efficient mixed-integer planning for UAVs in cluttered environments. In: IEEE International Conference on Robotics and Automation. Seattle, USA, pp. 42–49.
Mellinger D and Kumar V (2011) Minimum snap trajectory generation and control for quadrotors. In: IEEE International Conference on Robotics and Automation. Shanghai, China, pp. 2520–2525.
Tordesillas J, Lopez BT and How JP (2019) FASTER: Fast and safe trajectory planner for flights in unknown environments. In: IEEE International Conference on Intelligent Robots and Systems. Macau, China, pp. 1934–1940.
Sun W, Tang G and Hauser K (2020) Fast UAV trajectory optimization using bilevel optimization with analytical gradients. In: American Control Conference. pp. 82–87.
Patterson MA and Rao AV (2014) GPOPS-II: A MATLAB software for solving multiple-phase optimal control problems using hpadaptive gaussian quadrature collocation methods and sparse nonlinear programming. ACM Transactions on
Mathematical Software 41(1): 1–37.
Ground Truth
https://github.com/ZJU-FAST-Lab/GCOPTER

Performance
How good is the spatial-temporal deformation?
Gao F, Wang L, Zhou B, Zhou X, Pan J and Shen S (2020) Teach-Repeat-Replan: A complete and robust system for aggressive flight in complex environments. IEEE Transactions on Robotics 36(5): 1526–1545.
Deits R and Tedrake R (2015b) Efficient mixed-integer planning for UAVs in cluttered environments. In: IEEE International Conference on Robotics and Automation. Seattle, USA, pp. 42–49.
Mellinger D and Kumar V (2011) Minimum snap trajectory generation and control for quadrotors. In: IEEE International Conference on Robotics and Automation. Shanghai, China, pp. 2520–2525.
Tordesillas J, Lopez BT and How JP (2019) FASTER: Fast and safe trajectory planner for flights in unknown environments. In: IEEE International Conference on Intelligent Robots and Systems. Macau, China, pp. 1934–1940.
Sun W, Tang G and Hauser K (2020) Fast UAV trajectory optimization using bilevel optimization with analytical gradients. In: American Control Conference. pp. 82–87.
Patterson MA and Rao AV (2014) GPOPS-II: A MATLAB software for solving multiple-phase optimal control problems using hpadaptive gaussian quadrature collocation methods and sparse nonlinear programming. ACM Transactions on
Mathematical Software 41(1): 1–37.
https://github.com/ZJU-FAST-Lab/GCOPTER

Performance
How good is the spatial-temporal deformation?

Performance
How good is the spatial-temporal deformation?

Homework
3D Minimum Jerk Trajectory Generation
...
...
0P
1P
2P
2NP 
1NP 
NP 1R t  2R t  1NR t
 NR t
1T 2T 1NT  NT
Input:
3-d pos, vel, and acc at start and terminal stamp;
(M-1) 3-d waypoint pos;
M durations for each trajectory pieces.
Output:
Coefficients of 3-d minimum jerk trajectory.
Requirement:
Use optimality conditions.

Thanks for Listening!

<!-- course-full-migration:phyai:18-移动机器人运动规划新版-8ad84aea -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 18-移动机器人运动规划新版 · 12

Model Predictive Control
 Lecture 6
D. Eng. Candidate in Robotics
Zhejiang University
Jialin Ji主讲人

Outline
• Reactive Control & Optimal Control  strengths and weakness
• What is Model Predictive Control (MPC)? Why MPC?
• Brief history of MPC & research using MPC in robotics
• MPC design  pipeline and parameters choices
• Linear MPC  quadratic programming & MPC and LQR
• Explicit MPC
• Linear Time-Varying MPC and Nonlinear MPC
• Tube MPC
• Hybrid MPC
• Model Predictive Contouring Control (MPCC)

Reactive Control
The Control Task: trajectory following for example
• Ideal case:
• Real case:
Mellinger, Daniel, and Vijay Kumar. "Minimum snap trajectory generation and control for quadrotors." 2011 IEEE international conference on robotics and automation. IEEE, 2011.
eepp = pp − ppdddddd, eevv = vv − vvdddddd
FFdddddd = −KKppeepp − KKvveevv + mmmmzzww + mmaadddddd
errors on position and velocity
control gains
mmaadddddd
FFdddddd
−mmmmzzww
zzbb
xxbb
yybb
xxww
zzww
yyww
mmaa = FF − mmmmzzww
FFdddddd = mmmmzzww + mmaadddddd zzbb,dddddd =
FFdddddd
FFdddddd
qqdddddd = qqzz ⊗ qqψψ desired thrust and attitude Autopilot
qqzz = 1 √2(1 + zzbb(3)) 1 + zzbb 3 , −zzbb 2 , zzbb 1 , 0 TT
Reactive Control

Reactive Control
Advantages of Reactive Control
• Easy to design
• Considers errors
Limitations of Reactive Control
• Non-trivial for more complex systems
• Control gains must be tuned manually
• No handling of coupled dynamics and constraints
• Ignores future decisions
Mellinger, Daniel, and Vijay Kumar. "Minimum snap trajectory generation and control for quadrotors." 2011 IEEE international conference on robotics and automation. IEEE, 2011.
PID controller:
separation into longitudinal and
lateral controllers ignores coupling
Legged robots:
too complex

• Model of the system dynamics
Optimal Control
xxkk+1 = ffdd xxkk, uukk initial condition
state input
xx0
̇ppxx = vv cos(φφ)
̇ppyy = vv sin(φφ)
̇φφ = vv LL tan(δδ)
̇vv = aa
Input: aa δδState:
ppxx
ppyy
vv
φφ
(ppxx, ppyy) Cartesian position of rear wheel
φφ vehicle orientation
vv velocity at rear wheel
aa longitudinal acceleration
δδ steering input
Vehicle length
φφ
φφ
• Kinematic Bicycle Model for e.g.
̇xx = ffcc xx, uu
How to best control the system?

Optimal Control Procedure
• Objective function
Optimal Control
min
uu0:NN−1
�
kk=0
NN−1
qq xxkk, uukk + pp(xxNN)
stage cost terminal cost
eekk = xxkk − xxkk rrddrr qq xxkk, uukk = eekk 2 + ρρΔuukk 2
tracking smoothing
final state
initial state
xxNN
xx0
pp xxNN = wwNN eeNN
2

Optimal Control Procedure
• Objective function
• Constraints
Optimal Control
min
uu0:NN−1
�
kk=0
NN−1
qq xxkk, uukk + pp(xxNN)
stage cost terminal cost
obstacle
mm xxkk, uukk ≤ 00
ppkk − ccOO
2
≥ (rr + rrdd)2
final state
initial state
xxNN
xx0
ccOOrr
aamin ≤ aa ≤ aamax
δδmin ≤ δδ ≤ δδmax
vvmin ≤ vv ≤ vvmax
xxkk+1 = ffdd xxkk, uukk
equality constraints
inequality constraints
lower and upper bounds:
collision avoidance
h xxkk, uukk = 00
(box constraints)
rrdd

Optimal Control Procedure
• Objective function
• Constraints
• Optimal solution vector
Optimal Control
min
uu0:NN−1
�
kk=0
NN−1
qq xxkk, uukk + pp(xxNN)
stage cost terminal cost
mm xxkk, uukk ≤ 00
xxkk+1 = ffdd xxkk, uukk
h xxkk, uukk = 00
zz∗ = uu0TT, ... , uuNN−1TT TT optimizer
Now we can best control the system using zz∗! Ideally, of course.
equality constraints
inequality constraints

Optimal Control
Difficulties of (Open-Loop) Optimal Control
• The dynamic model is usually inaccurate. Model errors accumulate over time.
• The optimizer we get zz∗ cannot be accurately applied.
• Long task-horizons make the problem intractable.
• The system may be affected by external disturbances.
ideally
Really

Use a dynamical model of the process to predict its future evolution and choose the “best” control action.
Model Predictive Control (MPC)
• Feedback of the measurement information
 Start from the estimated current state
• Optimize the best control sequence
 Find controls for limited preview into the future
• Receding horizon framework
 Apply only the first input, then re-plan
Borrelli, Francesco, Alberto Bemporad, and Manfred Morari. Predictive control for linear and hybrid systems. Cambridge University Press, 2017.
real model
prediction model
measurements
model-based
optimizer
update states
control inputs
finite time horizon

Model Predictive Control (MPC)
Receding horizon framework
Liniger, Alexander, Alexander Domahidi, and Manfred Morari. "Optimization-based autonomous racing of 1: 43 scale RC cars." Optimal Control Applications and Methods 36.5 (2015): 628-647.

Model Predictive Control (MPC)
Borrelli, Francesco, Alberto Bemporad, and Manfred Morari. Predictive control for linear and hybrid systems. Cambridge University Press, 2017.
• MPC Formulation (reference tracking  for e.g.)
Model Predictive Control (MPC)
Use a dynamical model of the process to predict its
future evolution and choose the “best” control action.
min
uu0,uu1,...,uuNN
�
kk
NN
yykk − rr tt
2
+ ρρΔuukk 2
s. t. xxkk+1 = ff xxkk, uukk
yykk = mm xxkk
xxmmmmmm ≤ xxkk ≤ xxmmmmxx
uummmmmm ≤ uukk ≤ uummmmxx
xx0 = xx(tt)
prediction model
constraints
state feedback

Model Predictive Control (MPC)
Other names:
• Open Loop Optimal Feedback
• Reactive Scheduling
• Receding Horizon Control
Advantages
• Considers future (although a limited future)
• Accounts for errors
• Reduces problem size (solver is usually warm-started with the previous solution)
Model Predictive Control (MPC)

Model Predictive Control (MPC)
 Process control  linear MPC (some nonlinear too)
 Automotive control  explicit, hybrid MPC
 Aerospace systems and UAVs  linear time-varying MPC
 Information and Communication Technologies (ICT)
(wireless nets, cloud)  distributed/decentralized MPC
 Energy, finance, automotive, water  stochastic MPC
 Industrial production  embedded optimization solvers for MPC
 Machine learning  data-driven MPC
1970-2000
2001-2010
>2005
>2005
>2010
>2010
today
Brief History of MPC

Model Predictive Control (MPC)
Research of MPC in Robotics
Bjelonic, Marko, et al. "Whole-body mpc and online gait sequence generation for wheeled-legged robots." 2021 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS). IEEE, 2020.
Whole-body MPC and online gait sequence
generation for wheeled-legged robots
Nan, Fang, et al. "Nonlinear MPC for Quadrotor Fault-Tolerant Control." arXiv preprint arXiv:2109.12886 (2021).
Nonlinear MPC for Quadrotor Fault-
Tolerant Control

Design Parameters of MPC
• Prediction model  trade-off in choice of model family:
MPC Design
Kong, Jason, et al. "Kinematic and dynamic vehicle models for autonomous driving control design." 2015 IEEE intelligent vehicles symposium (IV). IEEE, 2015.
Liniger, Alexander, Alexander Domahidi, and Manfred Morari. "Optimization-based autonomous racing of 1: 43 scale RC cars." Optimal Control Applications and Methods 36.5 (2015): 628-647.
Kinematic Bicycle Model
̇xx = vvxx cos φφ − vvyy sin(φφ)
̇yy = vvxx sin φφ + vvyy cos(φφ)
̇φφ = ωω
̇vvxx =
1
mm FFrr,xx − FFrr,yy sin δδ + mmvvyyωω
̇vvyy =
1
mm (FFrr,yy + FFrr,yy cos δδ − mmvvxxωω)
̇ωω =
1
IIzz
(FFrr,yyllrr cos δδ − FFrr,yyllrr)
Dynamic Bicycle Model
vs. AccuracySimplicity
φφ
φφ
̇ppxx = vv cos(φφ)
̇ppyy = vv sin(φφ)
̇φφ = vv LL tan(δδ)
̇vv = aa

Design Parameters of MPC
• Prediction model  trade-off of accuracy and simplicity
• Cost function  vary in different requirements
MPC Design
Minimize deviation from reference
Maximize process inside track bounds

Design Parameters of MPC
• Prediction model  trade-off of accuracy and simplicity
• Cost function  vary in different requirements
• Prediction horizon  trade-off of computation overload and recursive feasibility
MPC Design
• Short prediction horizon
• Reduced computation
• Myopic behavior (potentially unsafe)
• Additional constraints at the end of the prediction
horizon can ensure recursive feasibility.

Design Parameters of MPC
• Prediction model  trade-off of accuracy and simplicity
• Cost function  vary in different requirements
• Prediction horizon
• Terminal constraints
• ...
MPC Design
 trade-off of computation overload and recursive feasibility

Linear MPC – Unconstrained Case
• Linear prediction model: �xxkk+1 = AAxxkk + BBuukk yykk = CCxxkk
• Relation between input and states:
• Forward simulation as matrix equation:
xxkk = AAkkxx0 + �
jj=0
kk−1
AAjjBBuukk−1−jj
xx1
xx2
⋮
xxNN−1
xxNN
=
BB 00 ⋯ 00
AABB BB ⋯ 00
⋮ ⋮ ⋱ ⋮
AANN−11BB AANN−22BB ⋯ BB
uu0
uu1
⋮
uuNN−1
+
AA
AA2
⋮
AANN
xx0

Linear MPC – Unconstrained Case
• Quadratic costs:
• Goal: find the best control sequence uu0:NN−1 ∗ that minimizes JJ
JJ = xxNN TT PPxxNN + �
kk=0
NN−1
xxkk TTQQxxkk + uukk TTRRuukk
Positive semi-definite
PP = PPTT ≻ 0
QQ = QQTT ≻ 0
RR = RRTT ≻ 0
JJ = xx0 TT QQxx0 +
xx1
xx2
⋮
xxNN−1
xxNN
TT QQ 00 00 ⋯ 00
00 QQ 00 ⋯ 00
⋮ ⋮ ⋱ ⋮ ⋮
00 ⋯ 00 QQ 00
00 00 ⋯ 00 PP
xx11
xx22
⋮
xxNN−11
xxNN
+
uu0
uu1
⋮
uuNN−1
TT RR 00 ⋯ 00
00 RR ⋯ 00
⋮ ⋮ ⋱ ⋮
00 ⋯ 00 RR
uu0
uu1
⋮
uuNN−1

Linear MPC – Unconstrained Case
JJ(zz, xx0 ) = xx0 TTQQxx0 +
xx1
xx2
⋮
xxNN−1
xxNN
TT QQ 00 00 ⋯ 00
00 QQ 00 ⋯ 00
⋮ ⋮ ⋱ ⋮ ⋮
00 ⋯ 00 QQ 00
00 00 ⋯ 00 PP
xx11
xx22
⋮
xxNN−11
xxNN
+
uu0
uu1
⋮
uuNN−1
TT RR 00 ⋯ 00
00 RR ⋯ 00
⋮ ⋮ ⋱ ⋮
00 ⋯ 00 RR
uu0
uu1
⋮
uuNN−1
�QQ �RR
xx1
xx2
⋮
xxNN−1
xxNN
=
BB 00 ⋯ 00
AABB BB ⋯ 00
⋮ ⋮ ⋱ ⋮
AANN−11BB AANN−22BB ⋯ BB
uu0
uu1
⋮
uuNN−1
+
AA
AA2
⋮
AANN
xx0
�SS zz �TT
JJ(zz, xx0 ) = SSzz + TTxx0
TT
QQ SSzz + TTxx0 + zzTTRRzz + xx0 TTQQxx0
=
1
2 zzTT2 RR + SS TT QQ SS zz + xx0 T 2TT TT QQ SSzz + 1 2 xx0 TT 2 QQ + TT TT QQ TT xx0
HH FF YY

Linear MPC – Unconstrained Case
JJ(zz, xx0 ) = 1 2 zzTTHHzz + xx0 TTFFzz + 1 2 xx0 TTYYxx0
• Condensed form of MPC:
The optimum is obtained by zeroing the gradient
zz =
uu0
uu1
⋮
uuNN−1
∇zzJJ zz, xx0 = HHzz + FFTTxx0 = 0  zz∗ = −HH−1FFTTxx0 (“batch” solution)
Wang, Yang, and Stephen Boyd. "Fast model predictive control using online optimization." IEEE Transactions on control systems technology 18.2 (2009): 267-278.
unconstrained linear MPC = linear state-feedback!
JJ(zz, xx0 ) =
1
2 zzTT2 RR + SS TT QQ SS zz + xx0 TT 2TT TT QQ SSzz + 1 2 xx0 TT 2 QQ + TT TT QQ TT xx0
HH FF YY

Linear MPC – Unconstrained Case
zz =
uu0
uu1
⋮
uuNN−1
xx1
⋮
xxNN
• Non-condensed form of MPC:
• Keep also xx1, ... , xxNN as optimization variables
• Equality constraints
More variables and constraints but very sparse
Wang, Yang, and Stephen Boyd. "Fast model predictive control using online optimization." IEEE Transactions on control systems technology 18.2 (2009): 267-278.
xxkk+1 = AAxxkk + BBuukk
JJ(zz, xx0 ) = xx0 TTQQxx0 +
uu0
uu1
⋮
xxNN−1
xxNN
TT RR 00 00 ⋯ 00
00 RR 00 ⋯ 00
⋮ ⋮ ⋱ ⋮ ⋮
00 ⋯ 00 QQ 00
00 00 ⋯ 00 PP
uu00
uu11
⋮
xxNN−11
xxNN

MPC and Linear Quadratic Regulator (LQR)
• “Batch” solution: zz∗ = −HH−1FFTTxx0
• Analytically
• Still requires to invert a large  matrix HH−1
• Dynamic programming LQR
• Exploiting the sequential structure of the problem
• Bellman’s principle of optimality A  ...  B   ...  C
" An optimal policy has the property that, regardless of the decisions taken to enter a particular state, the
remaining decisions made for leaving that stage must constitute an optimal policy."

MPC and Linear Quadratic Regulator (LQR)
Dynamic programming LQR
• Exploiting the sequential structure of the problem
• Bellman’s principle of optimality
JJ = xxNN TT PPxxNN + �
kk=0
NN−1
xxkk TTQQxxkk + uukk TTRRuukk
xx0 TTQQxx0 → ⋯ → xxkk TTQQxxkk → ⋯ → xxNN TT PPxxNN
uu0 ∗ uukk ∗... ... uuNN−1 ∗zz∗

MPC and Linear Quadratic Regulator (LQR)
Dynamic programming LQR
• Break up the problem into smaller tail problems
uuNN−1 xxNN−1 = arg min uuNN−1 xxNN−1 TT QQxxNN−1 + uuNN−1 TT RRuuNN−1 + JJNN ∗ (AAxxNN−1 + BBuuNN−1)
JJNN ∗ xxNN ≜ xxNN TT PPxxNN
immediate cost cost-to-go
= arg min
uuNN−1
xxNN−1 TT AATTPPAA + QQ xxNN−1 + uuNN−1 TT BBTTPPBB + RR uuNN−1 + 2xxNN−1 TT AATTPPBBuuNN−1
const.
JJ = xxNN TT PPxxNN + �
kk=0
NN−1
xxkk TTQQxxkk + uukk TTRRuukk
JJNN−1 xxNN−1 ≜ xxNN−1 TT QQxxNN−1 + uuNN−1 TT RRuuNN−1 + JJNN ∗ xxNN
xxNN = AAxxNN−1 + BBuuNN−1
2 BBTTPPBB + RR uuNN−1 ∗ + 2BBTTPPAAxxNN−1 = 0Zeroing the gradient:
uuNN−1 ∗ xxNN−1 = KKxxNN−1 KK = − BBTTPPBB + RR −1BBTTPPAA

MPC and Linear Quadratic Regulator (LQR)
Dynamic programming LQR
• Recursively solve the tail problems
JJ = xxNN TT PPxxNN + �
kk=0
NN−1
xxkk TTQQxxkk + uukk TTRRuukk
JJNN−1 xxNN−1 = xxNN−1 TT AATTPPAA + QQ xxNN−1 + uuNN−1 TT BBTTPPBB + RR uuNN−1 + 2xxNN−1 TT AATTPPBBuuNN−1
uuNN−1 ∗ xxNN−1 = KKxxNN−1 KK = − BBTTPPBB + RR −1BBTTPPAA
JJNN−1 ∗ xxNN−1 = xxNN−1 TT AATTPPAA + QQ + AATTPPBBKK xxNN−1
JJNN−2 xxNN−2 ≜ xxNN−2 TT QQxxNN−2 + uuNN−2 TT RRuuNN−2 + JJNN−1 ∗ xxNN−1
...
PP = AA′PPAA + QQ − AA′PPBB BBTTPPBB + RR −1BBTTPPAA
JJNN ∗ xxNN ≜ xxNN TT PPxxNN
Algebraic Riccati Equationuu0 ∗ xx0 = KKxx0

MPC and Linear Quadratic Regulator (LQR)
Dynamic programming LQR
• Consider again the MPC cost function
• Update matrix PP and terminal gain KK iteratively
KK = − BBTTPPBB + RR −11 BBTTPPAA
PP = AATTPPAA + QQ + AATTPPBBKK
min
zz
xxNN TT PPxxNN + �
kk=0
NN−1
xxkk TTQQxxkk + uukk TTRRuukk
(unconstrained) MPC = LQR for any choice of the prediction horizon N
 Linear complexity in horizon NN
zz∗ = −HH−1FFTTxx0
“Batch” solution
OO(NN3) complexity
uu0 ∗ xx0 = KKxx0
...

Linear MPC with Delays
xx tt + 1 = AAxx tt + BBuu tt − ττ
• Linear model with delays
• Delay-free model:
�xx0 = xx tt + ττ ≈ �xx tt + ττ = AAττxx tt + �
jj=0
ττ−1
AAjj BBuu tt − ii − jj
Past inputs
• �xx tt + ττ can be computed by a more complex model (numerical solution of ODE).
• We must have the prediction horizon  NN ≥ ττ.

Constrained Linear MPC
Convex Quadratic Programming (QP)
min
zz
1
2 zzTTHHzz + xx0 TTFFzz
s. t. GGzz ≤ WW + SSxx0
(quadratic objective)
(linear constraints)
• Popular noncommercial QP solvers
• OOQP, OSQP, qpOASES, ECOS (SOCP)
• Popular Commercial QP solvers
• GUROBI, MOSEK (LPs, QPs, SOCPs, SDPs and MIPs ... )
JJ(zz, xx0 ) = 1 2 zzTTHHzz + xx0 TTFFzz + 1 2 xx0 TTYYxx0

Explicit MPC
Can we implement constrained linear MPC without an online QP solver?
• Online optimization: given xx tt , solve the problem at each time step tt
(the control law uu = uu0 ∗ xx is implicitly defined by the QP solver)
• Offline optimization: solve the QP in advance for all xx tt in a given range to find the
control law uu = uu0 ∗ xx explicity
 Multi-parametric Quadratic Programming (mpQP)
 Quadratic Programming (QP)

Explicit MPC
Example
JJ∗ xx = min
zz
JJ zz, xx = 1 2 zz2
s. t. zz ≤ 1 + 3xx
Borrelli, Francesco, Alberto Bemporad, and Manfred Morari. Predictive control for linear and hybrid systems. Cambridge University Press, 2017.
KKT condition:
zz + λλ = 0
λλ(zz − 3xx − 1) = 0
λλ ≥ 0
zz − 3xx − 1 ≤ 0
It can be proved that the multiparametric solution of a strictly convex QP is continuous and
piecewise affine.
− 1 3

Explicit MPC
The number of regions is (usually) exponential with the number of possible combinations of
active constraints.
Borrelli, Francesco, Alberto Bemporad, and Manfred Morari. Predictive control for linear and hybrid systems. Cambridge University Press, 2017.
Too many regions make explicit MPC less attractive, due to memory (storage of polyhedra)
and throughput requirements (time to locate xx0).
?

Linear Time-Varying MPC and Nonlinear MPC
xxkk+1 = AAxxkk + BBuukk  xxkk+1 = AAkk tt xxkk + BBkk tt uukk
• An LTV model can be obtained by linearizing a nonlinear model
• Linear Time-Varying (LTV) model
• Nonlinear model
̇xx = ff(xx, uu)
̇xx ≈ ff �xx, �uu + �∂∂ff ∂∂xx �xx,�uu xx − �xx + �∂∂ff ∂∂uu �xx,�uu uu − �uu
̇xx = AAccxx + BBccuu + ggcc

Linear Time-Varying MPC and Nonlinear MPC
• Convert linear model to discrete-time using forward Euler method
xxkk+1 − xxkk
TTdd
= AAccxxkk + BBcc uukk + ggcc
̇xx = AAcc xx + BBccuu + ggcc
xxkk+1 = (II + TTddAAcc)xxkk + TTddBBccuukk + TTddggcc
xxkk+1 = AAkk xxkk + BBkkuukk + ggkk
• Then we can solve a linear MPC online.

Linear Time-Varying MPC and Nonlinear MPC
• Example: Control longitudinal acceleration and steering angle of the vehicle simultaneously
for autonomous driving of tracking a reference trajectory
̇ppxx = vv cos(φφ)
̇ppyy = vv sin(φφ)
̇φφ = vv LL tan(δδ)
̇vv = aa
Input: aa δδ
State:
ppxx
ppyy
vv
φφ
(ppxx, ppyy) Cartesian position of rear wheel
φφ Vehicle orientation
LL Vehicle length
vv velocity at rear wheel
aa longitudinal acceleration
δδ steering input
φφ
φφ

Linear Time-Varying MPC and Nonlinear MPC
̇ppxx
̇ppyy
̇vv
̇φφ
=
0 0 − ̅vv sin �φφ cos �φφ
0 0 ̅vv cos �φφ sin �φφ
0 0 0 tan ̅δδ LL
0 0 0 0
ppxx
ppyy
vv
φφ
+
0 0
0 0
0 ̅vv LL 1 cos2 ̅δδ
1 0
aa
δδ +
̅vv �φφ sin �φφ
− ̅vv �φφ cos �φφ
0
− ̅vv LL ̅δδ cos2 ̅δδ
AAcc xx BBcc ggccuu
• Linearization and discretization:
̇ppxx = vv cos(φφ)
̇ppyy = vv sin(φφ)
̇φφ = vv LL tan(δδ)
̇vv = aa
̇ppxx = ̅vv cos �φφ + cos �φφ vv − ̅vv − vv sin( �φφ)(φφ − �φφ)
̇ppyy = ̅vv sin �φφ + sin �φφ vv − ̅vv + vv cos( �φφ)(φφ − �φφ)
̇φφ = ̅vv LL tan ̅δδ + tan ̅δδ LL vv − ̅vv + ̅vv LL 1 cos2 ̅δδ (δδ − ̅δδ)
̇vv = aa

Linear Time-Varying MPC and Nonlinear MPC
̇ppxx
̇ppyy
̇vv
̇φφ
=
0 0 − ̅vv sin �φφ cos �φφ
0 0 ̅vv cos �φφ sin �φφ
0 0 0 tan ̅δδ LL
0 0 0 0
ppxx
ppyy
vv
φφ
+
0 0
0 0
0 ̅vv LL 1 cos2 ̅δδ
1 0
aa
δδ +
̅vv �φφ sin �φφ
− ̅vv �φφ cos �φφ
0
− ̅vv LL ̅δδ cos2 ̅δδ
AAcc xx BBcc ggccuu
• Linearization and discretization:
xxkk+1 = (II + TTddAAcc)xxkk + TTddBBccuukk + TTddggcc
xxkk+1 = AAkk xxkk + BBkkuukk + ggkk

Linear Time-Varying MPC and Nonlinear MPC
ppxx − xxrrddrr
2
+ ppyy − yyrrddrr
2
+ wwvvΔaa2 + wwδδ Δδδ2
• Stage cost to minimize:
• Augmented model:
xx
uu kk+1 = AA BB 00 II xx uu kk + BB II Δuukk zz =
uu0
uu1
⋮
uuNN−1
or zz =
Δuu0
Δuu1
⋮
ΔuuNN−1
• Constraints on inputs and states:
aamin ≤ aa ≤ aamax
δδmin ≤ δδ ≤ δδmax
vvmin ≤ vv ≤ vvmax
 QP formulation
 Linear constrained QP formulation

Linear Time-Varying MPC and Nonlinear MPC
• Linearization at which point?
The chicken or the egg
• Some engineering techniques:
• Artificially given according to the reference trajectory
• Warm-start: linearize the model at the last solution uukk−1 ∗ , xxkk−1 ∗
Can we solve the nonlinear MPC directly?

Linear Time-Varying MPC and Nonlinear MPC
• (Nonconvex) NLP is harder to solve than QP
• Convergence to a global optimum may not be guaranteed
• Some NLP methods exist
• Sequential Quadratic Programming (SQP))
• Interior Point Methods
• Several embedded NMPC solvers exist
• FORCES Pro (MATLAB C code generator)
Nonlinear programming problem (NLP) and nonlinear MPC (NMPC)

Tube MPC
Nonlinear MPC:
• Use an independent nominal model of the system, and use a feedback controller to
ensure the actual state converges to the nominal state.
• Sometimes it’s hard to carry out system identification, especially for nonlinear systems
• Recursive feasibility and stability cannot be guaranteed for complex systems
Tube MPC:
an ancillary feedback controller is designed to keep the actual
state within an invariant “tube” around a nominal trajectory
computed neglecting disturbances.

Tube MPC
Tube MPC:
Example: three order integral model
pp
vv
aa kk+1
=
1 TTdd
1
2 TTdd2
0 1 TTdd
0 0 1
pp
vv
aa kk
+
1
6 TTdd3
1
2 TTdd2
TTdd
jjkk
pp, vv, aa, jj denote the position, velocity,
acceleration and jerk of the quadrotor.
Nominal Model
Optimization
Real system
feedback controller
3rd integral model
PID controller
disturbances
Inner loopOuter loop

Hybrid MPC
• Variables are binary-valued
xxll ∈ 0,1 mmll , uull ∈ 0,1 mmll
• Dynamics = finite state machine
• Logic constraints
• Variables are real-valued
xxcc ∈ Rmmcc , uucc ∈ Rmmcc
• Difference/differential equations
• Linear inequality constraints

Hybrid MPC
• Vehicle
continuous variables
(speed, torque, ...)
discrete command
(R, N, 1, 2, 3, ...)
continuous commands
(brakes & gas pedal)

Hybrid MPC
• converting logic relations into mixed-integer linear inequalities
Mixed Logical Dynamical (MLD) system
yy
bouncing ball for e.g. �
yykk+1 = yykk + vvkkttdd
yy > 0 → vvkk+1 = vvkk − mmttdd
yy ≤ 0 → vvkk+1 = − 1 − αα vvkk
We need a binary variable δδ = 0 oorr 1
−MM ∗ δδ ≤ yy ≤ MM ∗ (1 − δδ)
� −MM ∗ δδ ≤ vvkk+1 − vvkk + mmttdd ≤ MM ∗ δδ −MM ∗ 1 − δδ ≤ vvkk+1 + 1 − αα vvkk ≤ MM ∗ (1 − δδ)
collision or not

Hybrid MPC
• converting logic relations into mixed-integer linear inequalities
Mixed Logical Dynamical (MLD) system
• MLD models allow solving MPC, verification, state estimation, and fault detection
problems via mixed-integer programming.
• Further equivalences exist with other classes of hybrid dynamical systems, such as Linear
Complementarity (LC) systems.
−TTqq = mmLL ̈ppLL + mmLLmmee33
TT ll − ll0 = 0

Model Predictive Contouring Control (MPCC)
Liniger, Alexander, Alexander Domahidi, and Manfred Morari. "Optimization-based autonomous racing of 1: 43 scale RC cars." Optimal Control Applications and Methods 36.5 (2015): 628-647.
Optimization-based autonomous racing of 1: 43 scale RC cars

Model Predictive Contouring Control (MPCC)
CMPCC: Corridor-based Model Predictive Contouring Control for Aggressive Drone Flight
• Trade off tracking accuracy and travelling progress
• Terminal speed constraints guarantee feasibility
• Naturally resist external disturbances
• Corridor constraints guarantee safety
• QP formulation with less than 5ms onboard solving time
Ji, Jialin, et al. "CMPCC: Corridor-based model predictive contouring control for aggressive drone flight." International Symposium on Experimental Robotics. Springer, Cham, 2020.

Model Predictive Contouring Control (MPCC)
CMPCC: Corridor-based Model Predictive Contouring Control for Aggressive Drone Flight
Ji, Jialin, et al. "CMPCC: Corridor-based model predictive contouring control for aggressive drone flight." International Symposium on Experimental Robotics. Springer, Cham, 2020.
State:
Input:
xx(kk) = xx, vvxx, aaxx, yy, vvyy, aayy, zz, vvzz, aazz, θθ, vvθθ, aaθθ TT
uu(kk) = jjxx, jjyy, jjzz, jjθθ TT
JJ = min
xx,uu
�
kk=1
NN
{ �
μμ=xx,yy,zz
(μμ kk − ppμμ θθ kk 2 − qq ⋅ vvθθ (kk)}
vvθθ (0)
vvθθ (1)
vvθθ (2)vvθθ (3)
xx 0
xx 1
xx 2
xx 3xx 4
vvθθ (4)
Tracking error Progress

Model Predictive Contouring Control (MPCC)
CMPCC: Corridor-based Model Predictive Contouring Control for Aggressive Drone Flight
JJ = min
xx,uu
�
kk=1
NN
{ �
μμ=xx,yy,zz
(μμ kk − ppμμ θθ kk 2 − qq ⋅ vvθθ (kk)}
ss. tt. xx(kk+1) = AAddxx(kk) + BBdduu(kk) + gg(kk), kk = 1,2,3, ... , NN − 1
xxll ≤ xxkk ≤ xxuu, kk = 1,2,3, ... , NN − 1
uull ≤ uukk ≤ uuuu, kk = 1,2,3, ... , NN − 1
CCkk ⋅ xxkk, yykk, zzkk TT ≤ bbkk, kk = 1,2,3, ... , NN − 1
vvμμ NN ≤ vvttμμ, μμ = xx, yy, zz Φ
Ω
vvpp
Global trajectory
vvθθ (0)
vvθθ (1)
vvθθ (2)vvθθ (3)
xx 0
xx 1
xx 2
xx 3xx 4
vvθθ (4)
Tracking error Progress
Ji, Jialin, et al. "CMPCC: Corridor-based model predictive contouring control for aggressive drone flight." International Symposium on Experimental Robotics. Springer, Cham, 2020.

Model Predictive Contouring Control (MPCC)
Disturbance
occur!
Global reference trajectory
CMPCC trajectory
Polyhedron shaped flight corridor
Polygon tube
• Contact disturbance
CMPCC: Corridor-based Model Predictive Contouring Control for Aggressive Drone Flight
Ji, Jialin, et al. "CMPCC: Corridor-based model predictive contouring control for aggressive drone flight." International Symposium on Experimental Robotics. Springer, Cham, 2020.

Model Predictive Contouring Control (MPCC)
• Contact disturbance
CMPCC: Corridor-based Model Predictive Contouring Control for Aggressive Drone Flight
Ji, Jialin, et al. "CMPCC: Corridor-based model predictive contouring control for aggressive drone flight." International Symposium on Experimental Robotics. Springer, Cham, 2020.

Model Predictive Contouring Control (MPCC)
• Wind disturbance
Fan
Hit the Obstacle
Resist the wind
influence
CMPCC: Corridor-based Model Predictive Contouring Control for Aggressive Drone Flight

Summary
• Reactive Control & Optimal Control
• Model Predictive Control  receding horizon
• MPC design
• Linear MPC (unconstrained and constrained case)
• MPC and LQR
• MPC with delays
• Explicit MPC
• Linear Time-Varying MPC and Nonlinear MPC
• Tube MPC
• Hybrid MPC
• Model Predictive Contouring Control

Assignment
1. Implement MPC of tracking reference trajectory in C++;
2. Implement MPC with delays in C++;
3. Implement MPCC in C++ (optional);
The framework is ready, only coding for MPC problem formulation is required.

Reference
• https://www.youtube.com/watch?v=XaD8Lngfkzk
• http://cse.lab.imtlucca.it/~bemporad/mpc_course.html
• Borrelli, Francesco, Alberto Bemporad, and Manfred Morari. Predictive control for linear and hybrid systems.
Cambridge University Press, 2017.
• Mellinger, Daniel, and Vijay Kumar. "Minimum snap trajectory generation and control for quadrotors." 2011
IEEE international conference on robotics and automation. IEEE, 2011.
• Kong, Jason, et al. "Kinematic and dynamic vehicle models for autonomous driving control design." 2015 IEEE
intelligent vehicles symposium (IV). IEEE, 2015.
• Liniger, Alexander, Alexander Domahidi, and Manfred Morari. "Optimization‐based autonomous racing of 1:
43 scale RC cars." Optimal Control Applications and Methods 36.5 (2015): 628-647.
• Ji, Jialin, et al. "CMPCC: Corridor‐based model predictive contouring control for aggressive drone flight."
International Symposium on Experimental Robotics. Springer, Cham, 2020.

Thanks for Listening

<!-- course-full-migration:phyai:18-移动机器人运动规划新版-84e6e776 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 18-移动机器人运动规划新版 · 13

Motion Planning of
Swarm Robotics
 Lecture 7
D. Eng. Candidate in Robotics
Zhejiang University
Xin Zhou主讲人

Contents
 Multi-Agent Path Finding (MAPF)
 Velocity Obstacle (VO)
 Flocking Model
 Trajectory Planning for Swarms
 Formation

Contents
 Multi-Agent Path Finding (MAPF)

Background 1. Multi-Agent Path Finding (MAPF)
Warehouse Robot Navigation
Airport Surface Operation Train Scheduling
Image Credit: Jiaoyang Li in Computer Science at University of Southern California.

Problem Definition 1. Multi-Agent Path Finding (MAPF)
Given
• A graph GG = (VV, EE);
• A set of kk agents aa1, aa2, ⋯ , aakk, each with a start
location ssii ∈ VV and a target location ggii ∈ VV.
Goal
• Finds collision-free paths for all agents, and
• Minimizes the sum of their travel times.
Challenges
• How to solve MAPF
efficiently and effectively?

Problem Definition 1. Multi-Agent Path Finding (MAPF)
Actions
• Move: move to a neighboring location.
• Wait: wait at its current location.
Both actions take one timestep and have one-unit
cost.
Conflicts(= Collisions)
• Vertex conflict: two agents stay at the same
location at the same timestep.
• Edge conflict: two agents traverse the same edge
in opposite directions at the same timestep.

Rule-based suboptimal solvers 1. Multi-Agent Path Finding (MAPF)
PUSH AND SWAP[1]
• Agent ss with higher priority pushes agent rr from a degree-three vertex vv.
• Non-complete, non-optimal.
[1] Luna, Ryan J., and Kostas E. Bekris. "Push and swap: Fast cooperative path-finding with completeness guarantees." Twenty-Second International Joint Conference on Artificial Intelligence. 2011.

Search-based suboptimal solvers 1. Multi-Agent Path Finding (MAPF)
Hierarchical Cooperative A*(HCA*)[1]
The main idea: agents plan one by one according to some predefined order.
Former agents mark the vertexes they stayed as occupied at that time point.
• Easy to deploy;
• Non-complete, Non-optimal;
[1] Silver, David. "Cooperative pathfinding." Proceedings of the aaai conference on artificial intelligence and interactive digital entertainment. Vol. 1. No. 1. 2005.
A B C D
1
2
3
4
1
1
2
2
A B C D
1
2
3
4
1
1
2
2
A B C D
1
2 2
3 3
4 4
1
1
2
2
A B C D
1
2
3
4
1
1
2
2

Single-Agent A* 1. Multi-Agent Path Finding (MAPF)
• Treat the individual agents as a single ‘joint agent’.
• The state-space includes all permutations of placing kk agents in VV locations.
• Node number of the new graph: VV kk = VV × VV − 1 × VV − 2 × ⋯ VV − kk + 1 , complexity: OO(VVkk).
• 5 Agents in a 10*10 grid: New node number ≈ 1ee1e.
• Scales poorly.
A B C D
1
2
3
4
1
2
2
A B C D
1
2
3
4
1
1
2
2
A B C D
1
2
3
4
1
2
2
A B C D
1
2
3
4
1
2
2
A B C D
1
2
3
4
1
1
2
A B C D
1
2
3
4
1
2
1
1
1
2 2
1
Note: we ignore the Wait action for clarity
Open
List
...

Independence Detection (ID) 1. Multi-Agent Path Finding (MAPF)
ID attempts to detect independent groups of agents where there is an optimal solution for each group
such that the two solutions do not conflict.
[1] Standley, Trevor. "Finding optimal solutions to cooperative pathfinding problems." Proceedings of the AAAI Conference on Artificial Intelligence. Vol. 24. No. 1. 2010.
A B C D E F G H I J K
1 1 2 3
2 1 2 3
3
4
5
6
7 1 2 3 4 4 5 6
8 1 5,2 6,3 7 8
9
10 1 2
1
1
2
2
3
4
4
3
55
One
group

M*: An enhanced single-agent A* [1] 1. Multi-Agent Path Finding (MAPF)
The main idea: expending children in all directions for conflicting agents only, while expending only one
child for non-conflicting  agents.
• In general, nodes expand only one child where each agent makes its optimal move.
• When conflicts occur between qq agents at node nn, M* traces back from nn through all the ancestors
until the root node and all these nodes are placed back in OPEN set.
• Then qq conflicting agents will expend all their branches.
• Similar to ID.
[1] Wagner, Glenn, and Howie Choset. "M*: A complete multirobot path planning algorithm with performance bounds." 2011 IEEE/RSJ international conference on intelligent robots and systems. IEEE, 2011.
A B C D E F G H I J K
1 1 2 3
2 1 2 3
3
4
5
6
7 1 2 3
8 1 2 3
1
1
2
2
3
4
4
3
4
4

1
1
2
2
1. Multi-Agent Path Finding (MAPF)
[1] Sharon, Guni, et al. "Conflict-based search for optimal multi-agent pathfinding." Artificial Intelligence 219 (2015): 40-66.
Conflict-Based Search (CBS)
CBS[1] is a bi-level search algorithm that
solves MAPF optimally.
• The low level runs A* to plan paths for
single agents.
• The high level runs A* on the constraint
tree to resolve collisions.
High-level constraint tree (CT)
Agent 2 cannot be at
location B2 at
timestep 1.
Agent 1 cannot be at
location B2 at
timestep 1.
+ Agent 2 cannot be
at location C2 at
timestep 2.
Note: we ignore the Wait action for clarity
A B C D
1
2
3
4
1
1
Closed Set
Open Set
Low level: standard
A* search
A B C D
1
2
3
4
1
1
2
2
A B C D
1
2
3
4
1
1
2
2
A B C D
1
2
3
4
... ... ...
A B C D
1
2
3
4
1
1
2
2

1
1
2
2
1. Multi-Agent Path Finding (MAPF)
[1] Sharon, Guni, et al. "Conflict-based search for optimal multi-agent pathfinding." Artificial Intelligence 219 (2015): 40-66.
Conflict-Based Search (CBS)
A B C D
1
2
3
4
1
1
A B C D
1
2
3
4
1
1
2
2
A B C D
1
2
3
4
1
1
2
2
A B C D
1
2
3
4
... ... ...
A B C D
1
2
3
4
1
1
2
2
ff(nn): the cost of a low-level node in standard A* search.
ff(aaii): the cost of agent ii when A* is completed.
ff(NN): =∑ii=1 kk ff(aaii) the cost of high-level (CT) node NN
in high-level A* search.
ff aa1 = 4
ff NN = 4 + 4 = 8
ff NN = 8 ff NN = 8
ff NN = 1e

1. Multi-Agent Path Finding (MAPF)Conflict-Based Search (CBS)
NN: A  CT (high-level) node;
NN. ccccnnssccrraaiinnccss: A set of constraints imposed on each agent;
NN. ssccsssscciiccnn: A single consistent solution, solution, i.e., one
path for each agent that is consistent with NN. ccccnnssccrraaiinnccss.
NN. ccccsscc: The cost of the current solution. Here, it is the sum
of all agent costs.
RR: The root node;
SSSSSS(�): the sum of all single-agent cost.
OOOOEENN: The open list of CT.
(aaii, aajj , vv, cc): A tuple describing a conflict that agent aaii and aajj
stay in vertex vv together at timestep cc.
vv
[1] Sharon, Guni, et al. "Conflict-based search for optimal multi-agent pathfinding." Artificial Intelligence 219 (2015): 40-66.

1. Multi-Agent Path Finding (MAPF)
[1] Sharon, Guni, et al. "Conflict-based search for optimal multi-agent pathfinding." Artificial Intelligence 219 (2015): 40-66.
Conflict-Based Search (CBS)
Optimal Solvers
Single-Agent A*
M*
CBS
Suboptimal Solvers
PUSH AND SWAP
HCA*
Bounded
Suboptimal Solvers
BCBS
ECBS
Bounded  suboptimal solvers return a solution ff that
guarantees ff ≤ ωω � SS∗, where SS∗ is the cost of the unknown
optimal solution. ωω is user-defined.

Enhanced CBS (ECBS)
Heuristics hcc
- Number of conflicting agents
- Number of conflicting pairs
- Vertex cover
- Alternating heuristic [1]
[1] Röger, Gabriele, and Malte Helmert. "The more, the merrier: Combining heuristic estimators for satisficing planning." Twentieth International Conference on
Automated Planning and Scheduling. 2010.
Vertex: a conflicting agent
Edge: a conflict
1. Multi-Agent Path Finding (MAPF)

Enhanced CBS (ECBS)
[1] Röger, Gabriele, and Malte Helmert. "The more, the merrier: Combining heuristic estimators for satisficing planning." Twentieth International Conference on
Automated Planning and Scheduling. 2010.
Closed Set Open Set Focal Set Unexplored Vertexes
Focal Search
• We select a promising subset in OPEN as FOCAL according to a policy (function) ff1.
• We select the best node in FOCAL to evaluate according to another policy (function) ff2.
1. Multi-Agent Path Finding (MAPF)
The next to evaluate
ff1 of the Low Level
nn: Nodes; OOOOEENN: The open set of the low level;
ff nn = gg(nn) + h(nn): The general A* cost.
ffmin = ff nn |nn = min nn∈OOOOOOOO ff(nn)
FFOOSSFFFF = {nn|nn ∈ OOOOEENN, ff(nn) ≤ ωω � ffmin},
ff2 of the Low Level
ff2: nnnext = min nn∈FOCAL hcc(nn);
hcc(nn): Number of conflicting pairs (see previous slide)

Enhanced CBS (ECBS)
[1] Röger, Gabriele, and Malte Helmert. "The more, the merrier: Combining heuristic estimators for satisficing planning." Twentieth International Conference on
Automated Planning and Scheduling. 2010. The proof is in page 24.
Focal Search for the High Level
ff1 of the High Level
OOOOEENN: the open set of the high level; OOOOEENNii: the open set of the agent aaii in the low level;
ffmin(ii)=ff nn |nn = min nn∈OOOOOOOOii ff(nn); nn: low-level node; NN: high-level node;
FFLL NN = ∑ii=1 kk ffmin(ii); LLLL = min(FFLL NN |NN ∈ OOOOEENN);
NN. ccccsscc: sum of all agents’ solution costs in CT node NN (same to CBS);
FFOOSSFFFF = NN NN ∈ OOOOEENN, NN. ccccsscc ≤ ωω � LLLL .
ff2 of the High Level
ff2: NNnext = min OO∈FFOOFFFFFF hcc(NN);
hcc(NN): number of conflicting pairs.
1. Multi-Agent Path Finding (MAPF)

Enhanced CBS (ECBS)
The main idea
Bounded optimality: If we keep selecting the lowest-cost node in the OPEN set to evaluate, the solution is
optimal (original A*). Now we relief this by selecting from the FOCAL set which includes nodes with costs
no larger than (ωω � lowest-cost).
Quicker search: we choose nodes that are unlikely to have conflict with others (hcc) to reduce the number
of CT nodes generated.
1. Multi-Agent Path Finding (MAPF)
[1] Röger, Gabriele, and Malte Helmert. "The more, the merrier: Combining heuristic estimators for satisficing planning." Twentieth International Conference on
Automated Planning and Scheduling. 2010. The proof is in page 24.

Contents
 Velocity Obstacle (VO)

Background 2. Velocity Obstacle (VO)
Berg, Jur van den, et al. "Reciprocal n-body collision avoidance." Robotics research. Springer, Berlin, Heidelberg, 2011. 3-19.

Evolution 2. Velocity Obstacle (VO)
VO[1] (Velocity Obstacle)
↓
RVO[2] (Reciprocal Velocity Obstacle)
↓
ORCA[3] (Optimal Reciprocal Collision Avoidance)
[1] Fiorini P, Shiller Z. Motion planning in dynamic environments using velocity obstacles[J]. The International Journal of Robotics Research, 1998, 17(7): 760-772.
[2] Van den Berg J, Lin M, Manocha D. Reciprocal velocity obstacles for real-time multi-agent navigation[C]. 2008 IEEE International Conference on Robotics and Automation. IEEE, 2008: 1928-1935.
[3] Van Den Berg J, Guy S J, Lin M, et al. Reciprocal n-body collision avoidance[M]. Robotics research. Springer, Berlin, Heidelberg, 2011: 3-19.

Particle Model 2. Velocity Obstacle (VO)
rr
rr
⟺

Velocity Obstacle (VO) 2. Velocity Obstacle (VO)
vvxx
vvyy
VO FF|BB
LL
FF
Static Case

Velocity Obstacle (VO) 2. Velocity Obstacle (VO)
VO FF|BB(vvLL)
A
B vvLL
vvLL
Dynamic Case

Velocity Obstacle (VO) 2. Velocity Obstacle (VO)
Multiple Obstacle Case
A
vvAA,MAX
VO FF|BB1 (vvLL11 )
LL1
LL2 VO FF|BB2 (vvLL22 )
Goal

Velocity Obstacle (VO) 2. Velocity Obstacle (VO)
Control Loop
Sense positions and
velocities of other
robots
Compute VOFF|BB
with respect to
each other robot B
Select new velocity
using appropriate
strategies (such as
Linear Programming)
Apply velocity to
robot’s actuators /
Update position

Reciprocal Velocity Obstacle (RVO) 2. Velocity Obstacle (VO)
Oscillation of VO
The key problem: agents don’t
consider others’ velocities in the
next circle.
Van den Berg J, Lin M, Manocha D. Reciprocal velocity obstacles for real-time multi-agent navigation[C]. 2008 IEEE International Conference on Robotics and Automation. IEEE, 2008: 1928-1935.

Reciprocal Velocity Obstacle (RVO) 2. Velocity Obstacle (VO)
Oscillation Avoidance
Van den Berg J, Lin M, Manocha D. Reciprocal velocity obstacles for real-time multi-agent navigation[C]. 2008 IEEE International Conference on Robotics and Automation. IEEE, 2008: 1928-1935.

Reciprocal Velocity Obstacle (RVO) 2. Velocity Obstacle (VO)
Comparison
VO RVO
Van den Berg J, Lin M, Manocha D. Reciprocal velocity obstacles for real-time multi-agent navigation[C]. 2008 IEEE International Conference on Robotics and Automation. IEEE, 2008: 1928-1935.

Reciprocal Velocity Obstacle (RVO) 2. Velocity Obstacle (VO)
Main idea:
Each agent takes limited responsibility of velocity change.
We choose a new velocity vvFF ′ that is the average of its current velocity vvFF and a velocity
vv that lies outside the velocity obstacle.
RVO is a rule determining how much responsibility each agent should take.
A B
The Goal of AThe Goal of B
Solid line: current velocity;
Dotted line: planned velocity

Reciprocal Velocity Obstacle (RVO) 2. Velocity Obstacle (VO)
A
vvLL
RVO FF|BB(vvAA, vvLL)
vvAA
vvLL
RRRR FF|FF(vvCC)
A
vvCC
vvCC
No
avoidance
actions
Another agent
with the same
RVO strategy
RVO FF|BB(vvAA, vvLL) : the velocity
space of A that A of vvAA will be
in collision with B of  vvLL.
B B
vvAA + vvLL
22
vvAA

RVO BB|FF(vvLL, vvAA)
Reciprocal Velocity Obstacle (RVO) 2. Velocity Obstacle (VO)
A
vvLL
RVO FF|BB(vvAA, vvLL)
vvAA
vvLL
B
The criteria of collision avoidance is
(vvAA−vvLL)TT(ppAA − ppLL) ≥ e, i.e., their
relative velocity keeps them away.
A
vvAA
vvLL
B vvAA
A takes this half responsibility
B takes this half responsibility
Strict proof can be found in page 1931 of the paper:
Van den Berg J, Lin M, Manocha D. Reciprocal velocity
obstacles for real-time multi-agent navigation[C]. 2008 IEEE
International Conference on Robotics and Automation. IEEE,
2008: 1928-1935.

Reciprocal Velocity Obstacle (RVO) 2. Velocity Obstacle (VO)
Multiple Obstacle Case
Van den Berg J, Lin M, Manocha D. Reciprocal velocity obstacles for real-time multi-agent navigation[C]. 2008 IEEE International Conference on Robotics and Automation. IEEE, 2008: 1928-1935.

Optimal Reciprocal Collision Avoidance (ORCA) 2. Velocity Obstacle (VO)
vvAA ΔΔvv
A
OORRSSFFFF|BB ττ B
VOFF|BB ττ (vvLL)
Middle
point
perpendicular
The Main Idea: Each agent takes just half the responsibility.
Construction of OORRSSFFFF|BB ττ : see the demonstration.
Selection of optimal velocity: the optimal velocity change
for A is
1
2 ΔΔvv, for B is −
1
2 ΔΔvv.
Minimum
velocity change
Optimality definition and proof can be found in pages 6-9 of the paper:
Berg, Jur van den, et al. "Reciprocal n-body collision avoidance." Robotics
research. Springer, Berlin, Heidelberg, 2011. 3-19.

Optimal Reciprocal Collision Avoidance (ORCA) 2. Velocity Obstacle (VO)
VOFF|BB ττ (vvLL)
vvAA
A
B
ΔΔvv
vvLL ′ ← vvLL − ΔΔvv 22
VOFF|BB ττ (vvLL ′ )
vvAA
A
B
ΔΔvv
OORRSSFFFF|BB ττ

Optimal Reciprocal Collision Avoidance (ORCA) 2. Velocity Obstacle (VO)
Berg, Jur van den, et al. "Reciprocal n-body collision avoidance." Robotics research. Springer, Berlin, Heidelberg, 2011. 3-19.

Optimal Reciprocal Collision Avoidance (ORCA) 2. Velocity Obstacle (VO)
Multiple Obstacle Case
Berg, Jur van den, et al. "Reciprocal n-body collision avoidance." Robotics research. Springer, Berlin, Heidelberg, 2011. 3-19.

Optimal Reciprocal Collision Avoidance (ORCA) 2. Velocity Obstacle (VO)
Berg, Jur van den, et al. "Reciprocal n-body collision avoidance." Robotics research. Springer, Berlin, Heidelberg, 2011. 3-19.

Contents
 Flocking Model

Background 3. Flocking Model
[1] Vásárhelyi, Gábor, et al. "Optimized flocking of autonomous drones in confined environments." Science Robotics 3.20 (2018): eaat3536.

The Main Idea 3. Flocking Model
[1] Vásárhelyi, Gábor, et al. "Optimized flocking of autonomous drones in confined environments." Science Robotics 3.20 (2018): eaat3536.
The main idea: In order to fly like a flock of birds, each agent is controlled by three forces:
• Short-term: repulsive force vvrrrrrr to neighbors and obstacles;
• Medium-term: velocity alignment force vvffrriiccff that aligns the movement with neighbors;
• Long-term: attractive force to the goal vvffffffcckk;
The total force is the combination of above forces:
vvrrxxrr = vvrrrrrr + vvffrriiccff + vvffffffcckk.
Advantages: this strategy mimics the movements of natural animal community well.
Disadvantages: the performance is sensitive to parameter settings.
Candidate solutions: automatic parameter tuning using evolutionally strategies[1].

Contents
 Trajectory Planning for Swarms

Background 4. Trajectory Planning for Swarms
[1] Hönig, Wolfgang, et al. "Trajectory planning for quadrotor swarms." IEEE Transactions on Robotics 34.4 (2018): 856-869.
[1]

Background 4. Trajectory Planning for Swarms
Tordesillas, Jesus, and Jonathan P. How. "MADER: Trajectory planner in multiagent and dynamic environments." IEEE
Transactions on Robotics (2021).

Background 4. Trajectory Planning for Swarms

System Architecture 4. Trajectory Planning for Swarms
Centralized Decentralized
Synchronous Asynchronous
tt

Search/Sampling Based 4. Trajectory Planning for Swarms
Hybrid A*, RRT*, etc.

Search/Sampling Based 4. Trajectory Planning for Swarms
Liu, Sikang, Kartik Mohta, Nikolay Atanasov, and Vijay Kumar. "Towards search-based motion planning for micro aerial vehicles." arXiv preprint arXiv:1810.03071 (2018).
Plan only once for
each agent
Repeated planning
∴ generally used in ordered planning

Optimization Based 4. Trajectory Planning for Swarms
Optimization-based planning rooted in optimal control theory formulates trajectory planning as
min
xx
ff(xx)
s. t. GG(xx) ≤ 00
H xx = 00
,
where xx are trajectory parameters or actuator commands.
Standard reciprocal collision avoidance penalty: avoiding getting too close to each other at any
timestamp. One of the basic formulations:
ddii,jj cc = ppii cc − ppjj(cc) ,
∀ cc ∈ TT0, TTmm , CC − ddii,jj cc ≤ e.
ppii cc , ppjj(cc): the positions of agent ii and jj at time cc, respectively;
CC: the minimum allowed clearance between two agents.
The Basic Formulation

Optimization Based 4. Trajectory Planning for Swarms
Optimization-based planning rooted in optimal control theory formulates trajectory planning as
min
xx
ff(xx)
s. t. GG(xx) ≤ 00
H xx = 00
,
where xx are trajectory parameters.
Standard reciprocal collision avoidance penalty: avoiding getting too close to each other at any
timestamp. One of the basic formulations:
ddii,jj cc = ppii cc − ppjj(cc) ,
∀ cc ∈ TT0, TTmm , CC − ddii,jj cc ≤ e.
ppii cc , ppjj(cc): the positions of agent ii and jj at time cc, respectively;
CC: the minimum allowed clearance between two agents.
The Basic Formulation
How to formulate this part?

Optimization Based 4. Trajectory Planning for Swarms
Reciprocal Avoidance Formulation
ddii,jj cc = ppii cc − ppjj(cc) ,
∀ cc ∈ TT0, TTmm , CC − ddii,jj cc ≤ e.
• It contains infinite number of constraints as it holds for every timestamp
ppii cc
ppjj(cc)
ddii,jj cc
cc ∈ cc1, cc2, cc3, ⋯
Discretization
- Less Safe
- Computationally Efficient (Simple)
- Less Conservative
Convex Representation
- Safe
- Computationally Expensive (Complex)
- Conservative

Optimization Based 4. Trajectory Planning for Swarms
More about Convex Representation
Avoidance constraints between convex polyhedrons are nonconvex.
∴ We convert these constraints into distances between vertexes and planes.
Find a plane PPff on OO with the closest
distance to vertexes on EE
Optimize planes separating every two planes

Optimization Based 4. Trajectory Planning for Swarms
Optimization-based planning rooted in optimal control theory formulates trajectory planning as
min
xx
ff(xx)
s. t. GG(xx) ≤ 00
H xx = 00
,
where xx are trajectory parameters.
The Basic Formulation
How to solve this?
Nonconvex
Nonconvex
Nonconvex

Optimization Based 4. Trajectory Planning for Swarms
Sequential Convex Programming
min
xx
ff(xx)
s. t. GG(xx) ≤ 00
H xx = 00
,
Nonconvex
Nonconvex
Nonconvex
min
xx
̂ff (xx)
s. t. ̂GG (xx) ≤ 00
�H xx = 00
,
Convex
Convex
Affine
• Define a box-shape trust region TT(kk) around current point:
TT(kk) = xx xx − xx kk ≤ ρρ}
• Affine transformation using first order Taylor expansion:
�h xx |xx=xx kk ≈ h xx kk + ∇∇xxh xx kk TT (xx − xx kk )
• Convex transformation using second order Taylor expansion:
̂ff xx |xx=xx kk ≈ ff xx kk + ∇∇xxff xx kk TT xx − xx kk + (1/2) xx − xx kk TT (∇∇xxxx2 ff xx kk ) xx − xx kk
• Optimize it using general convex optimizers like mosek and gurobi to acquire xx kk+1 .
Repeat

Optimization Based 4. Trajectory Planning for Swarms
Penalty Method
min
xx
ff(xx)
s. t. GG(xx) ≤ 00
H xx = 00
, min
xx,ss
ff xx + μμ1 TTH xx 2 + μμ2 TT GG xx + ss22 2
• Starting from xx kk and ss(kk) (warm-start), general unconstrained nonlinear
optimizers like L-BFGS and MMA optimize for xx kk+1 and ss kk+1 .
• Enlarge μμ1 and μμ2 (μμ1 ≻ 00, μμ2 ≻ 00).
Repeat
• We define GG xx + ss22 = 00 to convert inequalities to equalities.
• (�)22: Rnn → Rnn, elementwise square.
• As μμ1 and μμ2 increase, H xx and GG xx + ss2 converg to 0 when feasible
solutions exist and we start from an appropriate xx 0 and  ss(0).

Optimization Based 4. Trajectory Planning for Swarms
Augmented Lagrangian Method
min
xx
ff(xx)
s. t. GG(xx) ≤ 00
H xx = 00
, min
xx,ss
ff xx + μμ1 TT
2 H xx 2 + μμ2 TT 2 GG xx + ss22 2 + λλ1 TTH xx + λλ2 TT GG xx + ss22
• Starting from xx kk and ss(kk) (warm-start), general unconstrained nonlinear
optimizers like L-BFGS and MMA optimize for xx kk+1 and ss kk+1 .
• Enlarge μμ1 and μμ2 (μμ1 ≻ 00, μμ2 ≻ 00).
• Update λλ:  λλ1 ← λλ1 + μμ1H xx kk+1 , λλ2 ← λλ2 + μμ2(GG xx kk+1 + ss(kk+1)22 )
Repeat
• We define GG xx + ss22 = 00 to convert inequalities to equalities.
• (�)22: Rnn → Rnn, elementwise square.
• Because of the presence of the Lagrange multiplier term,μμ can stay much smaller,
thus avoiding ill-conditioning.

Optimization Based 4. Trajectory Planning for Swarms
Our Engineering Strategy in Optimization: Multi-Objective Optimization + Safety Check
min
xx
�
iiεεII
wwii � JJii
- xx: Trajectory parameters; SS: The set of all penalties; wwii : Weight; JJii : Cost value.
- Fast: a penalty method with only one iteration.
- Extensible: compatible with various objectives.

Optimization Based 4. Trajectory Planning for Swarms
Our Engineering Strategy for Collision Avoidance: Discretization + Safety Check
Notes: Dynamical obstacle avoidance shares the same strategy.

Optimization Based 4. Trajectory Planning for Swarms
Our Engineering Strategy: System Architecture

Contents
 Formation
Formation slides are provided by Longji Yin

Preliminary: Graph Laplacian 5. Formation
For a weighted, undirected graph with N vertices
Adjacency Matrix:
Degree Matrix:
Laplacian Matrix:

Consensus-based Control 5. Formation
Consensus means the agreement of all agents on some features by negotiating with their neighbors
from arbitrary initial states.
Consider a single-integrator system.
Neighbors:
Information available:
Linear feedback scheme:
Consensus control law:

Consensus-based Control 5. Formation
1
2
3
5

Consensus-based Control 5. Formation
How Laplacian comes in?
Consider a graph      with edge weights        .
Laplacian:
State vector of the multi-agent system:
Consensus Law
Laplacian is positive semi-definite.
Lyap-function

Consensus-based Control 5. Formation
How formation comes in?
displacement-based
Desired Formation:
Requirement: Connected Graph.
Property: Translational invariance
distance-based  (gradient control law)
Requirement: Rigid Graph.
Property: Translational and rotational invariance
1. Olfati-Saber, R., & Murray, R. M. (2004). Consensus problems in networks of agents with switching topology and time-
delays. IEEE Transactions on Automatic Control, 49(9), 1520–1533.
2. Krick, L., Broucke, M. E., & Francis, B. A. (2008). Stabilization of infinitesimally rigid formations of multi-robot
networks. In Proceedings of the 47th IEEE conference on decision and control (pp. 477–482).

Virtual Structure 5. Formation
Potential Field

Virtual Structure 5. Formation
Virtual Rigid Body(VRB): Consider the whole
formation as one rigid body.
Teleoperation -> VRB -> Agents
Virtual Structure + Potential Field(Vector Field)
Formation and Transformation
D. Zhou, Z. Wang, and M. Schwager, “Agile coordination and assistive collision avoidance for quadrotor swarms using virtual structures, ”IEEE Transactions on Robotics, vol. 34, no. 4, pp. 916–923, 2018.
Potential Field

Virtual Structure 5. Formation
1. Vector field for formation:
2. Vector field for VRB from obstacles:
Vector fields.
3. Vector field for agents from obstacles:
4. Vector field for agents from neighbors:
VRB with obstacles VF1
VF2
VF3/4

Shape Vector 5. Formation
Formation model using shape vectors
Shape vectors describing relative positions and headings.
Definition of formation error on individual agent:
Minimization:  Trajectory:
For QP scheme:
M. Turpin, N. Michael, and V. Kumar, “Trajectory design and control for aggressive formation
flight with quadrotors,” Autonomous Robots, vol. 33, no. 1, pp. 143–156, 2012.

Formation Rearrangement 5. Formation
Default formation: a set of vertex positions.
Then any formation in the space is from
Optimal formation rearrangement:
Task reassignment:
J. Alonso-Mora,  M. Schwager, and D. Rus, “Distributedmulti-robot formation control among obstacles:
A geometric and optimization approach with consensus,” in 2016 ICRA, 2016, pp.5356–5363.

Formation similarity metric 5. Formation
1. Model the formation using one undirected graph.
2. Weight the edges with functions of Euclidean distance.
3. Calculate the representation matrices of the graphs.
4. Calculate the symmetric nomalized laplacian.
5. Calculate the formation metric.
Frobenius Norm: Dirichlet Energy:
Similarity Metric
Quan, L., Yin, L., Xu, C., & Gao, F. (2021). Distributed Swarm Trajectory Optimization for Formation Flight in Dense Environments Accepted by ICRA 2022.

Formation similarity metric 5. Formation
Similarity Metric
Property 1:  Invariance w.r.t. translation, rotation, and scaling ( Sim(3)  ).
Translational and rotational invariance:  this metric is Euclidean-distance-based.
Scaling invariance:  Laplacian is normalized by the degree matrix.
Property 2:  Differentiable w.r.t agent positions

Formation similarity metric 5. Formation
How the Sim(3) invariance contributes?
It can achieve more flexible formation maneuvers, e.g.  passing a corridor.

Thanks for Listening

<!-- course-full-migration:phyai:18-移动机器人运动规划新版-53a72ba8 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 18-移动机器人运动规划新版 · 1

Classic Local
Planning Frameworks
for Mobile Robots
 Lecture 8
Ph.D. Candidate in Robotics
Zhejiang University
Qianhao Wang主讲人

Fast-Planner[1]
[1] Zhou B, Gao F, Wang L, et al. Robust and efficient quadrotor trajectory generation for fast autonomous flight[J]. IEEE RA-L, 2019.

Fast-Planner
Hybrid A*
Iterative Time
Adjustment
Trajectory  Optimization
calculate cost
and gradient
gradient
descent update curve
Front-End
Back-End
[1] Zhou B, Gao F, Wang L, et al. Robust and efficient quadrotor trajectory generation for fast autonomous flight[J]. IEEE RA-L, 2019.

B-Spline Trajectory Optimization
Back-End
 B-Spline
 Convex Hull Property
 Problem Formulation

Trajectory Representation
Back-End
• 5ttt order polynomial trajectory:
xx tt = cc0 + cc1tt + cc2tt2 + cc3tt3 + cc4tt4 + cc5tt5
• Boundary conditions
• Solve:
Position Velocity Acceleration
tt = 0 aa 0 0
tt = TT bb 0 0
Trajectory parametrization
No intermediate condition

Back-End
Trajectory Optimization

Trajectory Representation
Back-End
BB tt = 1 − tt PP0 + ttPP1
tt ∈ 0,1

Trajectory Representation
Back-End
XX = 1 − tt PP0 + ttPP1
YY = 1 − tt PP1 + ttPP2
BB = 1 − tt XX + ttYY
tt ∈ 0,1
BB tt = 1 − tt 2PP0 + 2 1 − tt ttPP1 + tt2PP2
tt ∈ 0,1
PP0
PP1
PP2
XX
YY
PP0XX
PP0PP1
= PP1YY PP1PP2 = tt tt ∈ 0,1
BB
XXBB
XXYY = PP0XX PP0PP1 = PP1YY PP1PP2 = tt

Back-End
Bezier Curve
BB tt = 1 − tt 3PP0 + 3 1 − tt 2ttPP1 + 3 1 − tt tt2PP2 + tt3PP3
tt ∈ 0,1
BB tt = �
ii=0
nn−1
RRii,nn tt PPii
RRii,nn tt = CCnnii ttii 1 − tt nn−ii

Back-End
Bezier Curve
http://nurbscalculator.in/

Back-End
Bezier Curve
BB tt = �
ii=0
nn−1
RRii,nn tt PPii RRii,nn tt = CCnnii ttii 1 − tt nn−ii tt ∈ 0,1
• The order of the curve increases with the increase of control points.
• Changing a single control point affects the entire trajectory.
CC tt = �
ii=0
nn
NNii,pp tt QQii
B-Spline

B-Spline
Back-End
• A B-spline is a piecewise polynomial uniquely determined by its degree ppbb, a set of NN + 1 control
points QQ0, QQ1, ... , QQNN and a knot vector tt0, tt1, ... , ttMM , in which QQii ∈ R33, ttmm ∈ R and MM = NN +
ppbb + 1. A B-spline trajectory is parameterized by time tt, where tt ∈ [ttppbb , ttMM−ppbb ].

Back-End
pp ss tt = ss tt TMMppbb+1qqmm
ss tt = 1 ss tt ss2 tt ... ssppbb tt T
qqmm = QQm−ppbb QQm−ppbb+1 QQm−ppbb+2 ... QQm
T
• For a uniform B-spline, each knot span Δttmm = ttmm+1 − ttmmhas identical value Δtt .
• To evaluate the position at time tt ∈ [ttmm, ttmm+1) ⊂ [ttppbb , ttMM−ppbb ], we first normalize tt as ss tt = tt − ttmm /Δtt .
Then the position can be evaluated using the matrix representation [1]:
MMppbb+1 = 1 3!
1 4
−3 0
3 −6
−1 3
0
3
3
−3
0
0
0
1
ppbb = 3
Uniform B-Spline
degree ppbb
control points QQ0, QQ1, ... , QQNN
knot vector tt0, tt1, ... , ttMM
[1]K. Qin, “General matrix representations for b-splines,” Visual Comput.,vol. 16, no. 3, pp. 177–186, 2000.
CC tt = �
ii=0
nn
NNii,pp tt QQii
B-Spline

B-Spline : Basis Function
Back-End
• B-Spline has three main elements: knots, control point and degree.
• Let UU be a set of mm + 1 non-decreasing numbers, uu0 <= uu2 <= uu3 <= ⋯ <= uumm. The uuii are
called knots, the set UU the knot vector, and the half-open interval [uuii, uuii+1) the ii-th knot span.
• To define B-spline basis functions, we need one more parameter, the degree of these basis
functions, pp. The ii-th B-spline basis function of degree pp, written as NNii,pp uu , is defined recursively
as follows ( which is usually referred to as the Cox-de Boor recursion formula):
NNii,0 uu = �1 0 if uuii ≤ uu < uuii+1 otherwise
NNii,pp uu = uu − uuii uuii+pp − uuii NNii,pp−1 uu + uuii+pp+1 − uu uuii+pp+1 − uuii+1 NNii+1,pp−1 uu
CC uu = �
ii=0
nn
NNii,pp uu QQiiCC tt = �
ii=0
nn
NNii,pp tt QQii

Back-End
NNii,0 uu = �1 0 if uuii ≤ uu < uuii+1 otherwise
NNii,pp uu = uu − uuii uuii+pp − uuii NNii,pp−1 uu + uuii+pp+1 − uu uuii+pp+1 − uuii+1 NNii+1,pp−1 uu
NN0,1 uu = uu − uu0 uu1 − uu0 NN0,0 uu + uu2 − uu uu2 − uu1 NN1,0 uu = uuNN0,0 uu + 2 − uu NN1,0 uu
NN0,0 uu NN1,0 uu NN2,0 uu
NN0,1 uu = uu − uu0 uu1 − uu0 NN0,0 uu + uu2 − uu uu2 − uu1 NN1,0 uu = uuNN0,0 uu + 2 − uu NN1,0 uu
B-Spline : Basis Function
• For example, if we have four knots uu0 = 0, uu1 = 1, uu2 = 2, uu3 = 3, uu4 = 4, knot spans 0, 1 and 2
are [0,1), [1,2), [2,3), [3,4) and the basis functions of degree 0 are:
NN0,1 uu NN1,1 uu

Back-End
NN0,2 uu = uu − uu0 uu2 − uu0 NN0,1 uu + uu3 − uu uu3 − uu1 NN1,1 uu = 0.5uuNN0,1 uu + 0.5 3 − uu NN1,1 uuNN0,2 uu = uu − uu0 uu2 − uu0 NN0,1 uu + uu3 − uu uu3 − uu1 NN1,1 uu = 0.5uuNN0,1 uu + 0.5 3 − uu NN1,1 uu
B-Spline : Basis Function
NNii,0 uu = �1 0 if uuii ≤ uu < uuii+1 otherwise
NNii,pp uu = uu − uuii uuii+pp − uuii NNii,pp−1 uu + uuii+pp+1 − uu uuii+pp+1 − uuii+1 NNii+1,pp−1 uu
uu0 = 0, uu1 = 1, uu2 = 2, uu3 = 3, uu4 = 4
NN0,2 uu = �
0.5uu2
0.5uu 2 − uu + 0.5(3 − uu)(uu − 1)
0.5(3 − uu)(3 − uu)
uu ∈ [0,1)
uu ∈ [1,2)
uu ∈ [2,3)

Back-End
NN0,2 uu = uu − uu0 uu2 − uu0 NN0,1 uu + uu3 − uu uu3 − uu1 NN1,1 uu = 0.5uuNN0,1 uu + 0.5 3 − uu NN1,1 uuNN0,2 uu = uu − uu0 uu2 − uu0 NN0,1 uu + uu3 − uu uu3 − uu1 NN1,1 uu = 0.5uuNN0,1 uu + 0.5 3 − uu NN1,1 uu
B-Spline : Basis Function
NNii,0 uu = �1 0 if uuii ≤ uu < uuii+1 otherwise
NNii,pp uu = uu − uuii uuii+pp − uuii NNii,pp−1 uu + uuii+pp+1 − uu uuii+pp+1 − uuii+1 NNii+1,pp−1 uu
uu0 = 0, uu1 = 1, uu2 = 2, uu3 = 3, uu4 = 4

Back-End
NN0,3 uu = uu − uu0 uu3 − uu0 NN0,2 uu + uu4 − uu uu4 − uu1 NN1,2 uu = 0.5uuNN0,1 uu + 0.5 3 − uu NN1,1 uu
NN0,2 uu = �
0.5uu2
0.5uu 2 − uu + 0.5(3 − uu)(uu − 1)
0.5(3 − uu)(3 − uu)
uu ∈ [0,1)
uu ∈ [1,2)
uu ∈ [2,3)
B-Spline : Basis Function
NNii,0 uu = �1 0 if uuii ≤ uu < uuii+1 otherwise
NNii,pp uu = uu − uuii uuii+pp − uuii NNii,pp−1 uu + uuii+pp+1 − uu uuii+pp+1 − uuii+1 NNii+1,pp−1 uu
NN0,3 uu = uu − uu0 uu3 − uu0 NN0,2 uu + uu4 − uu uu4 − uu1 NN1,2 uu = 1 3 uuNN0,2 uu + 1 3 4 − uu NN1,2 uu
NN1,2 uu = �
0.5 uu − 1 2
0.5(uu − 1) 3 − uu + 0.5(4 − uu)(uu − 2)
0.5(4 − uu)(4 − uu)
uu ∈ [1,2)
uu ∈ [2,3)
uu ∈ [3,4)
uu0 = 0, uu1 = 1, uu2 = 2, uu3 = 3, uu4 = 4

Back-End
NN0,3 uu = uu − uu0 uu3 − uu0 NN0,2 uu + uu4 − uu uu4 − uu1 NN1,2 uu = 0.5uuNN0,1 uu + 0.5 3 − uu NN1,1 uu
NN0,2 uu = �
0.5uu2
0.5uu 2 − uu + 0.5(3 − uu)(uu − 1)
0.5(3 − uu)(3 − uu)
uu ∈ [0,1)
uu ∈ [1,2)
uu ∈ [2,3)
B-Spline : Basis Function
NNii,0 uu = �1 0 if uuii ≤ uu < uuii+1 otherwise
NNii,pp uu = uu − uuii uuii+pp − uuii NNii,pp−1 uu + uuii+pp+1 − uu uuii+pp+1 − uuii+1 NNii+1,pp−1 uu
NN0,3 uu = uu − uu0 uu3 − uu0 NN0,2 uu + uu4 − uu uu4 − uu1 NN1,2 uu = 1 3 uuNN0,2 uu + 1 3 4 − uu NN1,2 uu
NN1,2 uu = �
0.5 uu − 1 2
0.5(uu − 1) 3 − uu + 0.5(4 − uu)(uu − 2)
0.5(4 − uu)(4 − uu)
uu ∈ [1,2)
uu ∈ [2,3)
uu ∈ [3,4)
NN0,3 uu = 1 6
uu3
uu2 2 − uu + uu 3 − uu uu − 1 + (4 − uu)(uu − 1)2
uu 3 − uu 2 + (uu − 1) 3 − uu 4 − uu + 4 − uu 2(uu − 2)
4 − uu 3
uu ∈ [0,1)
uu ∈ [1,2)
uu ∈ [2,3)
uu ∈ [3,4)
uu0 = 0, uu1 = 1, uu2 = 2, uu3 = 3, uu4 = 4

Back-End
• B-Spline has three main elements: knots, control point and degree.
pp ss tt = ss tt TMMppbb+1qqmm
ss tt = 1 ss tt ss2 tt ... ssppbb tt T
qqmm = QQm−ppbb QQm−ppbb+1 QQm−ppbb+2 ... QQm
T
ss tt = tt − ttmm /Δtt
B-Spline : Control Point
MM4 = 1 3!
1 4
−3 0
3 −6
−1 3
0
3
3
−3
0
0
0
1

Back-End
• With control points QQ0, QQ1, ... , QQNN and basis functions defined, a pp degree B-Spline CC uu can be
obtained as
CC uu = �
ii=0
nn
NNii,pp uu QQii
CCnnnnnn uu = �
ii=0
kk−1
NNii,pp uu QQii + NNkk,pp uu (QQii+vv) + �
ii=kk+1
nn
NNii,pp uu QQii
• If we move the control point QQii to the new position (QQii+vv), then the new B-spline CC uu is
= �
ii=0
nn
NNii,pp uu QQii + NNkk,pp uu vv
= CC uu + NNkk,pp uu vv
B-Spline Property 1 : move the control point

Back-End
• If we move the control point QQii to the new position (QQii+vv), then the new B-spline CC uu is
CCnnnnnn uu = CC uu + NNkk,pp uu vv
pp = 3
[uu0, uu1)
[uu1, uu2)
[uu2, uu3)
[uu3, uu4)
[uu4, uu5)
[uu5, uu6)
NN0,0
NN1,0
NN2,0
NN3,0
NN4,0
NN5,0
NN0,1
NN1,1
NN2,1
NN3,1
NN4,1
NN0,2
NN1,2
NN2,2
NN3,2
NN0,3
NN1,3
NN2,3
NN0,4
NN1,4
NN0,5
⋮ ⋮
⋮
⋮
⋮
⋮
⋮
Non-zero Domain
B-Spline Property 1 : move the control point

[uu0, uu1)
[uu1, uu2)
[uu2, uu3)
[uu3, uu4)
[uu4, uu5)
[uu5, uu6)
NN0,0
NN1,0
NN2,0
NN3,0
NN4,0
NN5,0
NN0,1
NN1,1
NN2,1
NN3,1
NN4,1
NN0,2
NN1,2
NN2,2
NN3,2
NN0,3
NN1,3
NN2,3
NN0,4
NN1,4
NN0,5
⋮ ⋮
⋮
⋮
⋮
⋮
⋮
Back-End
• With control points QQ0, QQ1, ... , QQNN and basis functions defined, a pp degree B-Spline CC uu can be
obtained as
CC uu = �
ii=0
nn
NNii,pp uu QQii
NN0,0 NN1,0 NN2,0 NN3,0 NN4,0
NN0,1 NN1,1 NN2,1 NN3,1
NN0,2 NN1,2 NN2,2
NN0,3 NN1,3
[uu0, uu1) [uu1, uu2) [uu2, uu3) [uu3, uu4) [uu4, uu5)
B-Spline Property 2

Back-End
• With control points QQ0, QQ1, ... , QQNN and basis functions defined, a pp degree B-Spline CC uu can be
obtained as
CC uu = �
ii=0
nn
NNii,pp uu QQii
NN0,0 NN1,0 NN2,0 NN3,0 NN4,0 NN5,0
NN0,1 NN1,1 NN2,1 NN3,1 NN4,1
NN0,2 NN1,2 NN2,2 NN3,2 NN4,2
NN0,3 NN1,3 NN2,3 NN3,3 NN4,3
[uu0, uu1) [uu1, uu2) [uu2, uu3) [uu3, uu4) [uu4, uu5) [uu5, uu6)
...
...
...
...
...
QQ0 QQ1 QQ2 QQ3
pp = 3
B-Spline Property 2

Back-End
pp = 3, mm = 3
NN0,0 NN1,0 NN2,0 NN3,0 NN4,0
NN0,1 NN1,1 NN2,1 NN3,1
NN0,2 NN1,2 NN2,2 NN3,2
NN0,3 NN1,3 NN2,3 NN3,3
[uu0, uu1) [uu1, uu2) [uu2, uu3) [uu3, uu4) [uu4, uu5)
...
...
...
QQ0 QQ1 QQ2 QQ3
...
Uniform B-Spline
B-Spline Property 2 extend to Uniform B-Spline
• With control points QQ0, QQ1, ... , QQNN and basis functions defined, a pp degree B-Spline CC uu can be
obtained as
CC uu = �
ii=0
nn
NNii,pp uu QQii
pp ss uu = ss uu TMM4qq3
ss uu = 1 ss uu ss2 uu ss3 uu T
qq3 = QQ0 QQ1 QQ2 QQ3 T
ss uu = uu − uu3 /Δuu

Back-End
NNmm−3,0 NNmm−2,0 NNmm−1,0 NNmm,0 NNmm+1,0
NNmm−3,1 NNmm−2,1 NNmm−1,1 NNmm,1
NNmm−3,2 NNmm−2,2 NNmm−1,2 NNmm,2
NNmm−3,3 NNmm−2,3 NNmm−1,3 NNmm,3
[uumm−3, uumm−2) [uumm−2, uumm−1) [uumm−1, uumm) [uumm, uumm+1) [uumm+2, uumm+3)
...
...
...
QQmm−3 QQmm−2 QQmm−1 QQmm
...
Uniform B-Spline
B-Spline Property 2 extend to Uniform B-Spline
CC uu = �
ii=0
nn
NNii,pp uu QQii NN0,3 uu = 1 6
uu3
uu2 2 − uu + uu 3 − uu uu − 1 + (4 − uu)(uu − 1)2
uu 3 − uu 2 + uu 3 − uu 4 − uu + 4 − uu 2(uu − 2)
4 − uu 3
uu ∈ [0,1)
uu ∈ [1,2)
uu ∈ [2,3)
uu ∈ [3,4)
NN0,3 tt = 1 6
tt3
tt2 2 − tt + tt 3 − tt tt − 1 + (4 − tt)(tt − 1)2
tt 3 − tt 2 + (tt − 1) 3 − tt 4 − tt + 4 − tt 2(tt − 2)
4 − tt 3
tt ∈ [0,1)
tt ∈ [1,2)
tt ∈ [2,3)
tt ∈ [3,4)
NNmm−3,3 = 1 6 4 − ss uu − 3 3
NNmm−3,3 = 1 6 1 − ss(uu) 3
NNmm−3,3 = 1 6 [−ss uu 3 + 3ss uu 2 − 3ss uu + 1]
NNmm−3,3 iiii [uumm, uumm+1)
tt = uu − uumm−3
∆uu
tt = uu − uumm−3 + uumm − uumm
∆uu
tt = uu − uumm + uumm − uumm−3
∆uu
tt = uu − uumm
∆uu + uumm − uumm−3 ∆uu
tt = ss uu + 3

Back-End
NNmm−3,0 NNmm−2,0 NNmm−1,0 NNmm,0 NNmm+1,0
NNmm−3,1 NNmm−2,1 NNmm−1,1 NNmm,1
NNmm−3,2 NNmm−2,2 NNmm−1,2 NNmm,2
NNmm−3,3 NNmm−2,3 NNmm−1,3 NNmm,3
[uumm−3, uumm−2) [uumm−2, uumm−1) [uumm−1, uumm) [uumm, uumm+1) [uumm+2, uumm+3)
...
...
...
QQmm−3 QQmm−2 QQmm−1 QQmm
...
Uniform B-Spline
B-Spline Property 2 extend to Uniform B-Spline
CC uu = �
ii=0
nn
NNii,pp uu QQii NN0,3 uu = 1 6
uu3
uu2 2 − uu + uu 3 − uu uu − 1 + (4 − uu)(uu − 1)2
uu 3 − uu 2 + uu 3 − uu 4 − uu + 4 − uu 2(uu − 2)
4 − uu 3
uu ∈ [0,1)
uu ∈ [1,2)
uu ∈ [2,3)
uu ∈ [3,4)
NN0,3 tt = 1 6
tt3
tt2 2 − tt + tt 3 − tt tt − 1 + (4 − tt)(tt − 1)2
tt 3 − tt 2 + (tt − 1) 3 − tt 4 − tt + 4 − tt 2(tt − 2)
4 − tt 3
tt ∈ [0,1)
tt ∈ [1,2)
tt ∈ [2,3)
tt ∈ [3,4)
NNmm−2,3
= 1 6 [ ss uu + 2 1 − ss uu 2
+ ss uu + 1 1 − ss uu 2 − ss uu
+ 2 − ss uu
2
ss uu ]
= 1 6 [3ss uu 3 − 6ss uu 2 + 4]
NNmm−2,3 iiii [uumm, uumm+1) tt = uu − uumm−2 ∆uu
tt = ss uu + 2

Back-End
NNmm−3,0 NNmm−2,0 NNmm−1,0 NNmm,0 NNmm+1,0
NNmm−3,1 NNmm−2,1 NNmm−1,1 NNmm,1
NNmm−3,2 NNmm−2,2 NNmm−1,2 NNmm,2
NNmm−3,3 NNmm−2,3 NNmm−1,3 NNmm,3
[uumm−3, uumm−2) [uumm−2, uumm−1) [uumm−1, uumm) [uumm, uumm+1) [uumm+2, uumm+3)
...
...
...
QQmm−3 QQmm−2 QQmm−1 QQmm
...
Uniform B-Spline
B-Spline Property 2 extend to Uniform B-Spline
CC uu = �
ii=0
nn
NNii,pp uu QQii NN0,3 uu = 1 6
uu3
uu2 2 − uu + uu 3 − uu uu − 1 + (4 − uu)(uu − 1)2
uu 3 − uu 2 + uu 3 − uu 4 − uu + 4 − uu 2(uu − 2)
4 − uu 3
uu ∈ [0,1)
uu ∈ [1,2)
uu ∈ [2,3)
uu ∈ [3,4)
NN0,3 tt = 1 6
tt3
tt2 2 − tt + tt 3 − tt tt − 1 + (4 − tt)(tt − 1)2
tt 3 − tt 2 + (tt − 1) 3 − tt 4 − tt + 4 − tt 2(tt − 2)
4 − tt 3
tt ∈ [0,1)
tt ∈ [1,2)
tt ∈ [2,3)
tt ∈ [3,4)
NNmm−1,3
= 1 6 [ ss uu + 1 2 1 − ss uu
+ ss uu + 1 2 − ss uu ss uu
+ ss uu 2 3 − ss uu ]
= 1 6 [−3ss uu 3 + 3ss uu 2 + ss(uu) + 1]
NNmm−1,3 iiii [uumm, uumm+1) tt = uu − uumm−1 ∆uu
tt = ss uu + 1

Back-End
NNmm−3,0 NNmm−2,0 NNmm−1,0 NNmm,0 NNmm+1,0
NNmm−3,1 NNmm−2,1 NNmm−1,1 NNmm,1
NNmm−3,2 NNmm−2,2 NNmm−1,2 NNmm,2
NNmm−3,3 NNmm−2,3 NNmm−1,3 NNmm,3
[uumm−3, uumm−2) [uumm−2, uumm−1) [uumm−1, uumm) [uumm, uumm+1) [uumm+2, uumm+3)
...
...
...
QQmm−3 QQmm−2 QQmm−1 QQmm
...
Uniform B-Spline
B-Spline Property 2 extend to Uniform B-Spline
CC uu = �
ii=0
nn
NNii,pp uu QQii NN0,3 uu = 1 6
uu3
uu2 2 − uu + uu 3 − uu uu − 1 + (4 − uu)(uu − 1)2
uu 3 − uu 2 + uu 3 − uu 4 − uu + 4 − uu 2(uu − 2)
4 − uu 3
uu ∈ [0,1)
uu ∈ [1,2)
uu ∈ [2,3)
uu ∈ [3,4)
NN0,3 tt = 1 6
tt3
tt2 2 − tt + tt 3 − tt tt − 1 + (4 − tt)(tt − 1)2
tt 3 − tt 2 + (tt − 1) 3 − tt 4 − tt + 4 − tt 2(tt − 2)
4 − tt 3
tt ∈ [0,1)
tt ∈ [1,2)
tt ∈ [2,3)
tt ∈ [3,4)
NNmm,3 = 1 6 ss(uu) 3
NNmm,3 iiii [uumm, uumm+1) tt = uu − uumm ∆uu
tt = ss uu

Back-End
NNmm−3,0 NNmm−2,0 NNmm−1,0 NNmm,0 NNmm+1,0
NNmm−3,1 NNmm−2,1 NNmm−1,1 NNmm,1
NNmm−3,2 NNmm−2,2 NNmm−1,2 NNmm,2
NNmm−3,3 NNmm−2,3 NNmm−1,3 NNmm,3
[uumm−3, uumm−2) [uumm−2, uumm−1) [uumm−1, uumm) [uumm, uumm+1) [uumm+2, uumm+3)
...
...
...
QQmm−3 QQmm−2 QQmm−1 QQmm
...
Uniform B-Spline
B-Spline Property 2 extend to Uniform B-Spline
CC uu = �
ii=0
nn
NNii,pp uu QQii
NNmm,3 = 1 6 ss(uu) 3
NNmm−1,3 = 1 6 [−3ss uu 3 + 3ss uu 2 + ss(uu) + 1]
NNmm−2,3 = 1 6 [3ss uu 3 − 6ss uu 2 + 4]
NNmm−3,3 = 1 6 [−ss uu 3 + 3ss uu 2 − 3ss uu + 1]
MM4 = 1 3!
1 4
−3 0
3 −6
−1 3
0
3
3
−3
0
0
0
1

Back-End
B-Spline Property 3
CC uu = �
ii=0
nn
NNii,pp uu QQii
NNii,0 uu = �1 0 if uuii ≤ uu < uuii+1 otherwise
NNii,pp uu = uu − uuii uuii+pp − uuii NNii,pp−1 uu + uuii+pp+1 − uu uuii+pp+1 − uuii+1 NNii+1,pp−1 uu
NN0,0 NN1,0 NN2,0 NN3,0 NN4,0 NN5,0
NN0,1 NN1,1 NN2,1 NN3,1 NN4,1
NN0,2 NN1,2 NN2,2 NN3,2 NN4,2
NN0,3 NN1,3 NN2,3 NN3,3 NN4,3
[uu0, uu1) [uu1, uu2) [uu2, uu3) [uu3, uu4) [uu4, uu5) [uu5, uu6)
...
...
...
...
...
QQ0 QQ1 QQ2 QQ3 QQ4

Back-End
B-Spline Property 3
CC uu = �
ii=0
nn
NNii,pp uu QQii
http://nurbscalculator.in/

Back-End
B-Spline Property 3
http://nurbscalculator.in/

Back-End
• The control points of the B-spline CC uu ’s first and second order derivatives VVii and AAii can be
computed by
VVii = pp(QQii+1 − QQii) uuii+pp+1 − uuii+1 AAii = (pp − 1)(VVii+1 − VVii) uuii+pp+1 − uuii+2
• The B-spline CC uu ’s first and second order derivatives be computed by
̇CC uu = �
ii=0
nn−1
NNii+1,pp−1 uu VVii ̈CC uu = �
ii=0
nn−2
NNii+2,pp−2 uu AAii
B-Spline Property 4 : the derivative of a B-spline is also a B-spline
• With control points QQ0, QQ1, ... , QQNN and basis functions defined, a pp degree B-Spline CC uu can be
obtained as
CC uu = �
ii=0
nn
NNii,pp uu QQii

Back-End
dd
dduu NNii,pp uu = pp uuii+pp − uuii NNii,pp−1 uu + −pp uuii+pp+1 − uuii+1 NNii+1,pp−1 uu
NNii,0 uu = �1 0 if uuii ≤ uu < uuii+1 otherwise
NNii,pp uu = uu − uuii uuii+pp − uuii NNii,pp−1 uu + uuii+pp+1 − uu uuii+pp+1 − uuii+1 NNii+1,pp−1 uu
• B-spline basis functions
• the derivative of  B-spline basis functions
B-Spline Property 4 : the derivative of a B-spline is also a B-spline

Back-End
dd
dduu NNii,pp uu = pp uuii+pp − uuii NNii,pp−1 uu + −pp uuii+pp+1 − uuii+1 NNii+1,pp−1 uu
• the derivative of  B-spline basis functions
• pp = 1
NN0,0 uu NN1,0 uu NN2,0 uu NN0,1 uu NN1,1 uu
uu0 uu1 uu2 uu3 uu0 uu1 uu2 uu3 uu0 uu1 uu2 uu3 uu0 uu1 uu2 uu3
dd
dduu NNii,1 uu = 1 uuii+1 − uuii NNii,0 uu + −1 uuii+2 − uuii+1 NNii+1,0 uu
Plug in pp-1 into the formula
dd
dduu NNii,pp−1 uu = pp − 1 uuii+pp−1 − uuii NNii,pp−2 uu + −(pp − 1) uuii+pp − uuii+1 NNii+1,pp−2 uu
B-Spline Property 4 : the derivative of a B-spline is also a B-spline

Back-End
• for pp − 1 (pp > 1) , we assume that the following formula is true
• for pp
NNii,pp uu = uu − uuii uuii+pp − uuii NNii,pp−1 uu + uuii+pp+1 − uu uuii+pp+1 − uuii+1 NNii+1,pp−1 uu
dd
dduu NNii,pp−1 uu = pp − 1 uuii+pp−1 − uuii NNii,pp−2 uu + −(pp − 1) uuii+pp − uuii+1 NNii+1,pp−2 uu
dd
dddd NNii,pp uu =
1
ddii+pp−ddii
NNii,pp−1 uu +
−1
ddii+pp+1−ddii+1
NNii+1,pp−1 uu +
dd −ddii
ddii+pp−ddii
dd
dddd NNii,pp−1 uu +
ddii+pp+1−dd
ddii+pp+1−ddii+1
dd
dddd NNii+1,pp−1 uu
B-Spline Property 4 : the derivative of a B-spline is also a B-spline

Back-End
dd
dddd NNii,pp uu =
1
ddii+pp−ddii
NNii,pp−1 uu +
−1
ddii+pp+1−ddii+1
NNii+1,pp−1 uu +
dd −ddii
ddii+pp−ddii
dd
dddd NNii,pp−1 uu +
ddii+pp+1−dd
ddii+pp+1−ddii+1
dd
dddd NNii+1,pp−1 uu
dd
dduu NNii,pp uu = 1 uuii+pp − uuii NNii,pp−1 uu + −1 uuii+pp+1 − uuii+1 NNii+1,pp−1 uu
+ uu − uuii
uuii+pp − uuii
pp − 1
uuii+pp−1 − uuii
NNii,pp−2 uu + − pp − 1 uuii+pp − uuii+1 NNii+1,pp−2 uu + uuii+pp+1 − uu uuii+pp+1 − uuii+1 pp − 1 uuii+pp − uuii+1 NNii+1,pp−2 uu + −(pp − 1) uuii+pp+1 − uuii+2 NNii+2,pp−2 uu
dd
dduu NNii,pp uu = 1 uuii+pp − uuii NNii,pp−1 uu + −1 uuii+pp+1 − uuii+1 NNii+1,pp−1 uu
+ pp − 1 uuii+pp − uuii uu − uuii uuii+pp−1 − uuii NNii,pp−2 uu + pp − 1 uuii+pp − uuii+1 uuii+pp+1 − uu uuii+pp+1 − uuii+1 − uu − uuii uuii+pp − uuii NNii+1,pp−2 uu − (pp − 1) uuii+pp+1 − uuii+2 uuii+pp+1 − uu uuii+pp+1 − uuii+1 NNii+2,pp−2 uu
uuii+pp+1 − uu
uuii+pp+1 − uuii+1
− uu − uuii
uuii+pp − uuii+1
= −1 + uuii+pp+1 − uu uuii+pp+1 − uuii+1 + 1 − uu − uuii uuii+pp − uuii = − uuii+pp+1 − uuii+1 uuii+pp+1 − uuii+1 + uuii+pp+1 − uu uuii+pp+1 − uuii+1 + uuii+pp − uuii uuii+pp − uuii − uu − uuii uuii+pp − uuii
uuii+pp+1 − uu
uuii+pp+1 − uuii+1
− uu − uuii
uuii+pp − uuii+1
= uuii+pp − uu uuii+pp − uuii − uu − uuii+1 uuii+pp+1 − uuii+1
B-Spline Property 4 : the derivative of a B-spline is also a B-spline

Back-End
dd
dduu NNii,pp uu = 1 uuii+pp − uuii NNii,pp−1 uu + −1 uuii+pp+1 − uuii+1 NNii+1,pp−1 uu
+ pp − 1 uuii+pp − uuii uu − uuii uuii+pp−1 − uuii NNii,pp−2 uu + pp − 1 uuii+pp − uuii+1 uuii+pp − uu uuii+pp − uuii − uu − uuii+1 uuii+pp+1 − uuii+1 NNii+1,pp−2 uu − (pp − 1) uuii+pp+1 − uuii+2 uuii+pp+1 − uu uuii+pp+1 − uuii+1 NNii+2,pp−2 uu
dd
dduu NNii,pp uu = 1 uuii+pp − uuii NNii,pp−1 uu + −1 uuii+pp+1 − uuii+1 NNii+1,pp−1 uu
+ pp − 1 uuii+pp − uuii uu − uuii uuii+pp−1 − uuii NNii,pp−2 uu + uuii+pp − uu uuii+pp − uuii+1 NNii+1,pp−2 uu − pp − 1 uuii+pp+1 − uuii+1 uu − uuii+1 uuii+pp − uuii+1 NNii+1,pp−2 uu + uuii+pp+1 − uu uuii+pp+1 − uuii+2 NNii+2,pp−2 uu
dd
dduu NNii,pp uu = pp uuii+pp − uuii NNii,pp−1 uu − pp uuii+pp+1 − uuii+1 NNii+1,pp−1 uu
dd
dduu NNii,pp uu = 1 uuii+pp − uuii NNii,pp−1 uu + −1 uuii+pp+1 − uuii+1 NNii+1,pp−1 uu + pp − 1 uuii+pp − uuii NNii,pp−1 uu − pp − 1 uuii+pp+1 − uuii+1 NNii+1,pp−1 uu
B-Spline Property 4 : the derivative of a B-spline is also a B-spline

Back-End
• With control points QQ0, QQ1, ... , QQNN and basis functions defined, a pp degree B-Spline CC uu and its
basis functions’ derivative can be obtained as
CC uu = �
ii=0
nn
NNii,pp uu QQii
dd
dduu NNii,pp uu = pp uuii+pp − uuii NNii,pp−1 uu + −pp uuii+pp+1 − uuii+1 NNii+1,pp−1 uu
̇CC uu = �
ii=0
nn
pp
uuii+pp − uuii
NNii,pp−1 uu + −pp uuii+pp+1 − uuii+1 NNii+1,pp−1 uu QQii
̇CC uu = �
ii=0
nn−1
NNii+1,pp−1 uu pp uuii+pp+1 − uuii+1 QQii+1 + −pp uuii+pp+1 − uuii+1 QQii
̇CC uu = �
ii=0
nn−1
NNii+1,pp−1 uu VVii VVii = pp(QQii+1 − QQii) uuii+pp+1 − uuii+1
B-Spline Property 4 : the derivative of a B-spline is also a B-spline

Back-End
̇CC uu = �
ii=0
nn−1
NNii+1,pp−1 uu VVii
VVii = pp(QQii+1 − QQii) uuii+pp+1 − uuii+1 AAii = (pp − 1)(VVii+1 − VVii) uuii+pp+1 − uuii+2
̈CC uu = �
ii=0
nn−2
NNii+2,pp−2 uu AAii
B-Spline Property 4 : the derivative of a B-spline is also a B-spline

Uniform B-Spline
Back-End
̇CC uu = �
ii=0
nn−1
NNii+1,pp−1 uu VVii
VVii = pp(QQii+1 − QQii) uuii+pp+1 − uuii+1
AAii = (pp − 1)(VVii+1 − VVii) uuii+pp+1 − uuii+2
̈CC uu = �
ii=0
nn−2
NNii+2,pp−2 uu AAii
VVii = 1 Δuu (QQii+1 − QQii)
Δuu = uumm+1 − uumm
AAii = 1 Δuu (VVii+1 − VVii)

Back-End
CC uu = �
ii=0
nn
NNii,pp uu QQii
NN0,0 NN1,0 NN2,0 NN3,0 NN4,0 NN5,0
NN0,1 NN1,1 NN2,1 NN3,1 NN4,1
NN0,2 NN1,2 NN2,2 NN3,2 NN4,2
NN0,3 NN1,3 NN2,3 NN3,3 NN4,3
[uu0, uu1) [uu1, uu2) [uu2, uu3) [uu3, uu4) [uu4, uu5) [uu5, uu6)
...
...
...
...
...
QQ0 QQ1 QQ2 QQ3
pp = 3
B-Spline Property  Summary
1. move the control point
2. control points to B-Spline
3. continuity
4. the derivative of a B-Spline is also a B-spline

B-Spline
Back-End
• A B-spline is a piecewise polynomial uniquely determined by its degree ppbb, a set of NN + 1 control
points QQ0, QQ1, ... , QQNN and a knot vector tt0, tt1, ... , ttMM , in which QQii ∈ R33, ttmm ∈ R and MM = NN +
ppbb + 1. A B-spline trajectory is parameterized by time tt, where tt ∈ [ttppbb , ttMM−ppbb ].
CC uu = �
ii=0
nn
NNii,pp uu QQii
NN0,0 NN1,0 NN2,0 NN3,0 NN4,0 NN5,0
NN0,1 NN1,1 NN2,1 NN3,1 NN4,1
NN0,2 NN1,2 NN2,2 NN3,2 NN4,2
NN0,3 NN1,3 NN2,3 NN3,3 NN4,3
[uu0, uu1) [uu1, uu2) [uu2, uu3) [uu3, uu4) [uu4, uu5) [uu5, uu6)
...
...
...
...
...
QQ0 QQ1 QQ2 QQ3
pp = 3
NN6,0
[uu6, uu7)
NN5,1

Convex Hull Property
Back-End
ppbb = 3
QQ1
QQ0
QQ2
QQ3 QQ4
QQ5
QQ6
QQ7
yy
xx
xx
yy VV1
VV0
VV2
VV3
VV4
VV5VV6

• For the safety of the B-spline, we need to ensure that all its convex hulls are collision-free.
• Equivalently, we need to ensure that ddt > 0, where ddt is the distance between any one occupied
voxel and any one point QQt in the convex hull.
• By the triangle inequality, we have
• Since point QQt is inside the convex hull, we have
Convex Hull Property
Back-End
illustration of ensuring that a convex hull of
the B-spline (ppbb = 3) is collision-free.
ddt > ddcc − rrt
If we ensure:
then the convex hull is guaranteed to be collision-free.
ddcc > 0, rrjj,jj+1 < ddcc 3 , jj ∈ 1,2,3
rrt ≤ rr12 + rr23 + rr34
ddt > ddcc − rr12 + rr23 + rr34

Problem Formulation
Back-End
xx
yy
yy = ff xx
• For a ppbb degree B-spline trajectory defined by (NN + 1) control
points QQ0, QQ1, ... , QQNN .
• The boundary state is determined.
• The first and last ppbb control points should not be changed.
• We optimize the subset of  (NN + 1 − 2ppbb) control points
QQppbb , QQppbb+1, ... , QQNN−ppbb .
• The overall cost function is defined as
fftttttttttt = λλ1ffss + λλ2ffcc + λλ3 ffvv + fftt
In Fast-Planner, ppbb =3
smoothness collision limits on velocity and acceleration
knot span Δttmm = ttmm+1 − ttmmhas identical value
Δtt ,which is determined before optimization.

Problem Formulation: smoothness cost ffss
Back-End
• We define the smoothness cost fs by a function that captures the geometric information of the
trajectory and does not depend on time allocation, unlike many recent works that use integral of
the squared snap or jerk.
• The reason is that after optimization the time allocation may be adjusted
ffss = �
ii=ppbb−1
NN−ppbb+1
QQii+1 − QQii + QQii−1 − QQii 2
QQii+1QQii−1
QQii
1
2 QQii+1 − QQii + QQii−1 − QQii 2
min ffss

Problem Formulation: dynamic feasibility cost ffvv + fftt
Back-End limits on velocity and acceleration
• We penalize velocity or acceleration along the trajectory exceeding maximum allowable value
vvmmttmm and aammttmm.
• The penalty for 1-D velocity vvμμ (μμ ∈ xx, yy, zz ) is
FFvv vvμμ = � vvμμ2 − vvmmttmm2 2
0
vvμμ2 > vvmmttmm2
vvμμ2 ≤ vvmmttmm2
• The acceleration penalty has identical form.
vvμμ
FFvv vvμμ
−vvmmttmm vvmmttmm
FFtt aaμμ = � aaμμ2 − aammttmm2 2
0
aaμμ2 > aammttmm2
aaμμ2 ≤ aammttmm2

Back-End
• Thank to the convex hull property, for the dynamic feasibility, it suffices to constrain all velocity
and acceleration control points VV0, VV1, ... , VVNN−11 and AA0, AA1, ... , AANN−22 .
The first order derivative (velocity) of
a B-spline (ppbb = 3) is also a B-spline.
FFvv vvμμ = � vvμμ2 − vvmmttmm2 2
0
vvμμ2 > vvmmttmm2
vvμμ2 ≤ vvmmttmm2
ffvv = �
μμ∈
mm,yy,zz
�
ii=ppbb−1
NN−ppbb
FFvv VVii μμ , fftt = �
μμ∈
mm,yy,zz
�
ii=ppbb−2
NN−ppbb
FFtt AAii μμ
Problem Formulation: dynamic feasibility cost ffvv + fftt
limits on velocity and acceleration
VV1
VV2
VV3
xx
yy

Problem Formulation: collision cost ffcc
Back-End
• the collision cost is formulated as the repulsive force of the obstacles acting on each control point.
ddcc > 0, rrjj,jj+1 < ddcc 3 , jj ∈ 1,2,3 FFcc dd QQii = � dd QQii − ddttttt 2 0 dd QQii ≥ ddttttt dd QQii < ddttttt
ffcc = �
ii=ppbb
NN−ppbb
FFcc dd QQii
the distance between QQii and the closet obstacle
It clearly satisfies this requirement
rrjj,jj+1 are tunable parameters depend solely on the parameterization of the B-spline. In practice, as long as
we select rrjj,jj+1 that are significantly small (in our implementation rrjj,jj+1 < 0.2), the trajectory is safe in most
cases.

Back-End
FFcc dd QQii = � dd QQii − ddttttt 2 0 dd QQii ≥ ddttttt dd QQii < ddttttt
ffcc = �
ii=ppbb
NN−ppbb
FFcc dd QQii the distance between QQii and the closet obstacle
EEEEEEFF
∂∂
∂∂QQii
dd QQii trilinear interpolation from
Problem Formulation: collision cost ffcc
• the collision cost is formulated as the repulsive force of the obstacles acting on each control point.

Back-End
Problem Formulation: potential field

Back-End
 Time Adjustment
• Although we constrain kinodynamic feasibility in the path searching and optimization, sometimes
we get infeasible trajectories.
• The basic reason is that gradient information tends to lengthen the overall trajectory while pushing
it far from obstacles. Consequently, the quadrotor has to fly more aggressively in order to travel
longer distance within the same time, which unavoidably causes over aggressive motion if the
original motion is already near to the physical limits.
non-uniform B-splineuniform B-spline
• The B-spline CC uu ’s first and second order derivatives be computed by
̇CC tt = �
ii=0
nn−1
NNii+1,pp−1 tt VVii ̈CC tt = �
ii=0
nn−2
NNii+2,pp−2 tt AAiiVVii = pp(QQii+1 − QQii) ttii+pp+1 − ttii+1 AAii = (pp − 1)(VVii+1 − VVii) ttii+pp+1 − ttii+2

Back-End
• The penalty for 1-D velocity vvμμ (μμ ∈ xx, yy, zz ) in dynamic feasibility cost ffvv is
FFvv vvμμ = � vvμμ2 − vvmmttmm2 2
0
vvμμ2 > vvmmttmm2
vvμμ2 ≤ vvmmttmm2
• Let VVii ′ = VVii,mm ′, VVii,yy ′, VVii,zz ′ T be an infeasible control point of velocity.
• Let VVii,μμ ′ be the largest infeasible component, VVii,μμ ′ = vvmm
VVii = pp(QQii+1 − QQii) ttii+pp+1 − ttii+1
̇CC tt = �
ii=0
nn−1
NNii+1,pp−1 tt VVii
• VVii,μμ ′ is influenced by the duration (ttii+pp+1−ttii+1)
• If we change this duration to ( ̂ttii+pp+1− ̂ttii+1) = μμvv(ttii+pp+1 − ttii+1), then
VVii,μμ ′ changes to
�VVii,μμ = pp ̂ttii+pp+1 − ̂ttii+1 QQii+1 − QQii = 1 μμvv pp ttii+pp+1 − ttii+1 QQii+1 − QQii = 1 μμvv VVii,μμ ′
• Therefore, if we set μμvv =
vvmm
vvmmmmmm
, then the velocity is feasible.
�VVii,μμ = 1 μμvv VVii,μμ ′ = vvmmttmm vvmm VVii,μμ ′ = vvmmttmm
 Time Adjustment

Back-End
AAii = (pp − 1)(VVii+1 − VVii) ttii+pp+1 − ttii+2 • Let AAii,μμ ′ be the largest infeasible component, AAii,μμ ′ = aamm • The enforcement of acceleration feasibility is similar. • AAii,μμ ′is actually influenced by (ttii+pp+2−ttii+1) since it is coupled with VVii,μμ ′
and VVii+1,μμ ′
• We change ∆ttmm = ttmm+1 − ttmm to ∆ ̂ttmm = μμtt∆ttmm for mm ∈ {
}
ii + 1, ii + 2,
... , ii + pp + 1 , we get
VVii = pp(QQii+1 − QQii) ttii+pp+1 − ttii+1
̂AAii,μμ = pp − 1 ̂ttii+pp+1 − ̂ttii+2 �VVii+1,μμ − �VVii,μμ
̂AAii,μμ = 1 μμtt pp − 1 ttii+pp+1 − ttii+2 �VVii+1,μμ − �VVii,μμ
̂AAii,μμ = 1 μμtt pp − 1 ttii+pp+1 − ttii+2 1 μμtt VVii+1,μμ ′ − 1 μμtt VVii,μμ ′
̂AAii,μμ = 1 μμtt2 pp − 1 ttii+pp+1 − ttii+2 VVii+1,μμ ′ − VVii,μμ ′ = 1 μμtt2 AAii,μμ ′
�VVii,μμ = pp ̂ttii+pp+1 − ̂ttii+1 QQii+1 − QQii
�VVii,μμ = 1 μμtt pp ttii+pp+1 − ttii+1 QQii+1 − QQii
�VVii,μμ = 1 μμtt VVii,μμ ′• Therefore, if we set μμtt = ttmm ttmmmmmm 0.5 , then the acceleration is feasible.
̂AAii,μμ = 1 μμtt2 AAii,μμ ′ = aammttmm aamm AAii,μμ ′ = aammttmm
 Time Adjustment

Back-End
• The algorithm iteratively finds the infeasible
velocity and acceleration control points VV and
AA of the trajectory (Line 2) and adjust the
corresponding knot spans (Lines 3-10).
• Because a knot span Δttmm influences a few
control points, bounding μμvv and μμtt with two
constant ααvv and ααtt slightly larger than 1 (Line
5, 9) prevents any time span from being
extended excessively.
 Time Adjustment

Fast-Planner

Thanks for Listening

<!-- course-full-migration:phyai:18-移动机器人运动规划新版-68772e92 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 18-移动机器人运动规划新版 · 1

Local Planning for
Mobile Robots
 Lecture 8
Ph.D. Candidate in Robotics
Zhejiang University
Qianhao Wang主讲人

Ego-Planner[1]
[1] Zhou, Xin, et al. "Ego-planner: An esdf-free gradient-based local planner for quadrotors." IEEE Robotics and Automation Letters 6.2 (2020): 478-
485.

6.43
4.01
0
1.39
3.29
0.81
EWOK Fast-Planner Proposed
0
2
4
6
8
Time (ms)
ESDF updating time
Planning time
Computation Time
• An ESDF-free gradient-based local planner for autonomous flight is proposed.
• It significantly reduces the computation time while achieving impressive flight performance.
Ego-Planner

6.43
4.01
0
1.39
3.29
0.81
EWOK Fast-Planner Proposed
0
2
4
6
8
Time (ms)
ESDF updating time
Planning time
Computation Time
• Why not ESDF?
Ego-Planner
The trajectory gets stuck into a local minimum, which
is very common since the camera has no vision of the
back of the obstacle.

ESDF Updating Range
Covered Space During Optimizing
Final Trajectory (Blue Curve)
An ESDF Slice at 0.4m Height
Initial Trajectory (Dark Green Straight Line)
[1]. Usenko, Vladyslav, et al. "Real-time trajectory replanning for MAVs using uniform B-splines and a 3D circular buffer." 2017 IEEE/RSJ International
Conference on Intelligent Robots and Systems (IROS). IEEE, 2017.
• ESDF contains significant redundancy as illustrated below.
• ESDF computation takes up about 70% of total computation time stated in [1].
Ego-Planner

1. Trajectory moves away from obstacles without ESDF.
2. Computation time is reduced by only operating the necessary obstacles.
Ego-Planner

Ego-Planner
• A naive B-spline curve satisfying terminal constraints is
given, regardless of collision.
A Naïve Initial
B-spline Curve
Trajectory  Optimization
calculate cost
and gradient
gradient
descent update curve
Collision Avoidance
Force Estimation
Time Re-allocation and
Trajectory Refinement
check collision
Yes
No
formulate new optimization problem with the new
collision avoidance force

QQ
pp
vv
Obstacle
QQ
pp
• Extracting collision avoidance information denoted by {pp, vv} pair.
• Obstacle distance is defined as dd = (QQ − pp)TTvv.
Top view Oblique view
(The obstacle is concealed)
Trajectory
Ego-Planner
 Collision Avoidance Force Estimation

Obstacle
pp
vv
QQ dd = −0.8, ∂∂∂∂ ∂∂QQ = vv
dd = 0.8,
∂∂∂∂
∂∂QQ = vv
QQ
QQ dd = −0.5,
∂∂∂∂
∂∂QQ = vv
QQ dd = −0.1,
∂∂∂∂
∂∂QQ = vv
QQ
dd = 0.3,
∂∂∂∂
∂∂QQ = vv
• The trajectory then utilizes the distance and gradient information to escape collision.
• For example, require the obstacle distance dd = (QQ − pp)TTvv larger than 0.6 .
Ego-Planner
 Collision Avoidance Force Estimation

 Gradient-based Trajectory Optimization
Back-End
• the trajectory is parameterized by a uniform B-spline curve , which is uniquely determined by its
degree ppbb, NNcc control points QQ1, QQ2, ... , QQNN , and a knot vector tt1, tt2, ... , ttMM .
• each knot is separated by the same time interval Δttmm = ttmm+1 − ttmm .
slightly different from the paper of Fast-Planner
• the kkttt derivative of a B-spline is still a B-spline with order ppbb,kk = ppbb − kk.
• Since Δtt is identical alone , the control points of the velocity VVii, acceleration AAii, and jerk JJii curves are
obtained by
VVii = QQi+1 − QQi Δtt , AAii = VVi+1 − VVi Δtt , JJii = AAi+1 − AAi Δtt
• The optimization problem is then formulated as follows:
min
QQ
TT = λλssTTss + λλccTTcc + λλ∂∂TT∂∂
smoothness collision dynamic feasibility

 Smoothness penalty TTss
Back-End
TTss = �
ii=1
NNcc−2
AAii 2 2 + �
ii=1
NNcc−3
JJi 2 2
• In [1], the smoothness penalty is formulized as the time integral over square derivatives of the
trajectory (acceleration, jerk, etc.).
• In Fast-Planner , only geometric information of the trajectory is taken regardless of time allocation.
[1]  V. Usenko, L. von Stumberg, A. Pangercic, and D. Cremers, “Realtime trajectory replanning for mavs using uniform b-splines and a 3d circular
buffer,” in Proc. of the IEEE/RSJ Intl. Conf. on Intell. Robots and Syst.(IROS). IEEE, 2017, pp. 215–222.
• Penalize squared acceleration and jerk without time integration.
• Benefiting from the convex hull property, minimizing the control points of second and third order
derivatives of the B-spline trajectory is sufficient to reduce these derivatives along the whole curve.
combine

 Feasibility penalty TT∂∂
Back-End
TT∂∂ = �
ii=1
NNcc−1
ωωvv FF VVii + �
ii=1
NNcc−2
ωωaa FF AAii + �
ii=1
NNcc−3
ωωjj FF JJii
FF CC = �
rr=xx,yy,zz
ff(ccrr) ff ccrr =
aa1ccrr2 + bb1ccrr + cc1
−λλccmm − ccrr 3
0
−λλccmm + ccrr 3
aa2ccrr2 + bb2ccrr + cc2
(ccrr ≤ −ccjj)
(−ccjj < ccrr ≤ −λλccmm)
(−λλccmm < ccrr ≤ λλccmm)
(λλccmm < ccrr ≤ ccjj)
(ccjj ≤ ccrr)
• Feasibility is ensured by restricting the higher order derivatives of the trajectory on every single dimension.
• Thanks to the convex hull property, constraining derivatives of the control points is sufficient for
constraining the whole B-spline.
• FF ⋅ is a twice continuously differentiable metric function of higher order derivatives of control points.

 Feasibility penalty TT∂∂
Back-End
ff ccrr =
aa1ccrr2 + bb1ccrr + cc1
−λλccmm − ccrr 3
0
−λλccmm + ccrr 3
aa2ccrr2 + bb2ccrr + cc2
(ccrr ≤ −ccjj)
(−ccjj < ccrr ≤ −λλccmm)
(−λλccmm < ccrr ≤ λλccmm)
(λλccmm < ccrr ≤ ccjj)
(ccjj ≤ ccrr)
λλccmm ccjj−ccjj −λλccmm
• aa1, bb1, cc1, aa2, bb2, cc2 are chosen to meet the second-
order continuity.
• ccmm is the derivative limit, such as vvmmaaxx.
• ccjj is the splitting points of the quadratic interval
and the cubic interval.
• λλ < 1 − εε is an elastic coefficient with εε ≪ 1 to
make the final results meet the constraints, since
the cost function is a tradeoff of all weighted terms.

 Collision penalty TTcc
Back-End
jjcc ii, jj = �
0
cciijj 3
3ssffcciijj 2 − 3ssff 2cciijj + ssff 3
(cciijj ≤ 0)
(0 < cciijj≤ ssff)
(ssff < cciijj)
cciijj = ssff − ddiijj
ddiijj = (QQii − ppiijj) ⋅ vviijj
jjcc QQii = �
jj=1
NNpp
jjcc ii, jj
TTcc = �
ii=1
NNcc
jjcc QQii = �
ii=1
NNcc
�
jj=1
NNpp
jjcc ii, jj
• Collision penalty pushes control points away from obstacles. This is achieved by adopting a safety
clearance ssff and punishing control points until ddiijj > ssff.
• The cost on each QQii is evaluated independently and accumulated from all corresponding pp, vv jj pairs.
The cost value produced by pp, vv jj pairs on QQii is:
a twice continuously differentiable penalty function
• NNpp is the number of pp, vv jj pairs belonging to
QQii . The cost value added to QQii :
• Combining costs on all QQii yields the total collision
cost is

continuous
 Collision penalty TTcc
Back-End
∂∂TTcc
∂∂QQii
= �
ii=1
NNcc
�
jj=1
NNpp
∂∂jjcc ii, jj
∂∂QQii
∂∂jjcc ii, jj
∂∂QQii
= ∂∂jjcc ii, jj ∂∂cciijj ∂∂cciijj ∂∂QQii = ∂∂jjcc ii, jj ∂∂cciijj ∂∂cciijj ∂∂ddiijj ∂∂ddiijj ∂∂QQii = − ∂∂jjcc ii, jj ∂∂cciijj vviijj
• Unlike traditional ESDF-based methods, which compute gradient by trilinear interpolation, we obtain
gradient by directly computing the derivative of TTcc with respect to QQii .
cciijj = ssff − ddiijj
ddiijj = (QQii − ppiijj) ⋅ vviijj
jjcc ii, jj = �
0
cciijj 3
3ssffcciijj 2 − 3ssff 2cciijj + ssff 3
(cciijj ≤ 0)
(0 < cciijj≤ ssff)
(ssff < cciijj)
∂∂TTcc
∂∂QQii
= �
ii=1
NNcc
�
jj=1
NNpp
vviijj �
0
−3cciijj 2
−6ssffcciijj + 3ssff 2
(cciijj ≤ 0)
(0 < cciijj≤ ssff)
(ssff < cciijj)
discontinuous

 Time Re-allocation and Trajectory Refinement
Back-End
• Fast-Planner parameterizes the trajectory as a nonuniform B-spline and iteratively lengthen a subset
of knot spans when some segments exceed derivative limits.
• One knot span Δttmm influences multiple control points and vice versa, leading to high-order
discontinuity to the previous trajectory when adjusting knot spans near the start state.
CC uu = �
ii=0
nn
NNii,pp uu QQii
• a pp degree B-Spline CC uu

 Time Re-allocation and Trajectory Refinement
Back-End
• In Ego-Planner, a uniform B-spline trajectory ΦΦffis re-generated with reasonable time re-allocation
according to the safe trajectory ΦΦss.
• Then, an anisotropic curve fitting method is proposed to make ΦΦfffreely optimize its control points to
meet higher order derivative constraints while maintaining a nearly identical shape to ΦΦss.
obtained from Gradient-based Trajectory Optimization
Time Re-allocation
Trajectory Refinement
Get Initial Value Optimization

Back-End
 Time Re-allocation
• In as Fast-Planner does, we compute the limits exceeding ratio.
rree = mmaamm ⁄VVii,rr vvmm , ⁄AAjj,rr aamm ,
3
⁄JJkk,rr jjmm , 1
ii ∈ 1, ... , NNcc − 1 , jj ∈ 1, ... , NNcc − 2 , kk ∈ 1, ... , NNcc − 3 , rr ∈ mm, yy, zz
∆tt′ = rree∆tt
detailed in ppt of Fast-Planner
• A notion with subscript mm represents the limitation of a derivative (vvmm is vvmmaaxx).
• rree indicates how much we should lengthen the time allocation for ΦΦff relative to ΦΦss.
• Then we obtain the new time span of ΦΦff:
tt1, tt2, ... , ttMM tt1 , tt2′, ... , ttMM′

Back-End
 Trajectory Refinement:  Initial Value
ΦΦss tt = ss tt TMMppbb+1qqmm
ss tt = 1 ss tt ss2 tt ... ssppbb tt T
qqmm = QQm−ppbb QQm−ppbb+1 ... QQm
T
ss tt = tt − ttmm /Δtt
• the new time span of ΦΦff, ∆tt′, is initially generated under boundary constraints while maintaining the
identical shape and control points number to ΦΦss, by solving a closed-form min-least square problem.
ΦΦff tt = ss′ tt TMMppbb+1qqmm′
ss′ tt = 1 ss′ tt ss′2 tt ... ss′ppbb tt T
qqmm′ = QQm−ppbb ′ QQm−ppbb+1 ′ ... QQm ′ T
ss′ tt = tt − ttmm′ /Δtt′
tt1, tt2, ... , ttMM tt1 , tt2′, ... , ttMM′
assumption: tt1 = 0, ttmm′ = rreettmm ΦΦff rreett = ΦΦss tt , tt ∈ ttrraajjttccttttrryy dduurraattiittdd ttff ΦΦss

Back-End
 Trajectory Refinement:  Initial Value
ΦΦff rreett = ΦΦss tt , tt ∈ ttrraajjttccttttrryy dduurraattiittdd ttff ΦΦss
• For knot span tt1 , tt2 , ... , ttMM , A B-spline trajectory is parameterized by time tt, where tt ∈ [ttppbb+1, ttMM−ppbb ].
And MM = NN + ppbb + 1.
assumption: tt1 = 0
ttmm′ = rreettmm
ss′ ttppbb+1′ T MMppbb+1 QQ1 ′ QQ2 ′ ... QQppbb+1 ′ T = ΦΦff rreettppbb+1 = ΦΦss ttppbb+1
ss′ ttppbb+2′ T MMppbb+1 QQ2 ′ QQ3 ′ ... QQppbb+22 ′ T = ΦΦff rreettppbb+2 = ΦΦss ttppbb+2
ss′ ttNN′ TMMppbb+1 QQNN−ppbb ′ QQNN−ppbb+1 ′ ... QQNN ′ T = ΦΦff rreettNN = ΦΦss ttNN
⋮
̇ΦΦff rreett = ̇ΦΦss tt
̈ΦΦff rreett = ̈ΦΦff tt
At the start and end of the
trajectory
AAQQ′ = bb QQ′ = QQ1 ′ QQ2 ′ ... QQNN ′ Ta closed-form min-least square problem:

Back-End
 Trajectory Refinement:  Optimization
• After obtaining the initial value of ΦΦff, the smoothness and feasibility are then refined by optimization.
min
QQ
TT′ = λλssTTss + λλffTTff + λλ∂∂TT∂∂
smoothness curve fitting dynamic feasibility

Back-End
• TTff is formulated as the integral of anisotropic displacements from points ΦΦff ααTT′ to the
corresponding ΦΦss ααTT , where TT′and TT are the trajectory duration of ΦΦff and ΦΦss ,αα ∈ 0,1
• Since the fitted curve ΦΦss is already collision-free, we assign the axial displacement of two curves with
low penalty weight to relax smoothness adjustment restriction, and radial displacement with high
penalty weight to avoid collision.
• To achieve this, we use the spheroidal metric.
ddaa αα = ΦΦff ααTT′ − ΦΦss ααTT � ̇ΦΦss ααTT ̇ΦΦss ααTT
ddrr αα = ΦΦff ααTT′ − ΦΦss ααTT × ̇ΦΦss ααTT ̇ΦΦss ααTT
TTff = �
0
1 ddaa αα 2
aa2 + ddrr αα 2 bb2 dαα
where aa and bb are semi-major and semi-minor axis
of the ellipse.
 Trajectory Refinement:  Fitting penalty TTff

Thanks for Listening

<!-- course-full-migration:phyai:18-移动机器人运动规划新版-ccb350f5 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 18-移动机器人运动规划新版 · 1

Map for Mobile Robots
Ph.D. Candidate in Robotics
Zhejiang University
Qianhao Wang主讲人

Occupancy Grid Map
Euclidean Signed Distance Field

Occupancy Grid Map[1]
[1]  https://www.cs.cmu.edu/~16831-f14/notes/F14/16831_lecture06_agiri_dmcconac_kumarsha_nbhakta.pdf

Occupancy Gird Map

Gird Map
• In trajectory planning, we need to know which places are obstacles and which places are
passable. Grid map is a widely used method.
• By dividing the map into grids, each grid is filled with binary values (0 or 1, 0 means free; 1
means occupied) according to whether it is an obstacle or not.
occupied free

Occupancy Gird Map
• In practice , the sensor measurement data is noisy and uncertain.
• The basic idea of the occupancy grid is to represent a map of the environment as an evenly
spaced field of binary random variables each representing the presence of an obstacle at
that location in the environment.
• Based on existing observations of a grid , occupancy grid algorithms compute approximate
posterior estimates for these random variables.

Occupancy Gird Map
For a grid mmii in occupancy grid map,
• the probability of the grid state being occupied: pp mmii = 1 , called  pp mmii ,
• the probability of the grid state being free : pp mmii = 0 , called pp mmii ,
note that pp mmii = 1 − pp mmii .
For observations zz ,
• the observation that we get at the tt-th time is denoted as zztt.
 Notation Definition
pp mmii = 1 ⟶ pp mmii
pp mmii = 0 ⟶ pp mmii
Calculate the posterior probability of
the grid state based on
existing observations
Calculate pp mmii|zz1:tt and pp mmii|zz1:tt

Occupancy Gird Map
 Bayesian Filter
• The probability of the grid state being occupied
pp mmii|zz1:tt = pp zztt|zz1:tt−1, mmii pp mmii|zz1:tt−1 pp zztt|zz1:tt−1
Bayes Formula: pp AA BB =
pp(BB|AA)pp(AA)
pp(BB)
zz1, zz2, zz3, ... , zztt−1, zztt, can also be written as:zz1:tt−1, zztt
Expansion based on
Bayes Formulapp mmii|zz1:tt = pp zztt|zz1:tt−1, mmii pp mmii|zz1:tt−1 pp zztt|zz1:tt−1
pp mmii|zztt = pp zztt|mmii pp mmii pp zztt

Occupancy Gird Map
• The probability of the grid state being occupied
pp mmii|zz1:tt = pp zztt|zz1:tt−1, mmii pp mmii|zz1:tt−1 pp zztt|zz1:tt−1
pp mmii|zz1:tt = pp zztt|mmii pp mmii|zz1:tt−1 pp zztt|zz1:tt−1
pp mmii|zz1:tt = pp mmii|zztt pp zztt pp mmii pp mmii|zz1:tt−1 pp zztt|zz1:tt−1
We then make the Markov assumption:
pp zztt|zz1:tt−1, mmii = pp zztt|mmii
Expansion based on Bayes Formula
 Bayesian Filter Bayes Formula: pp AA BB =
pp(BB|AA)pp(AA)
pp(BB)

Occupancy Gird Map
• The probability of the grid state being occupied
pp mmii|zz1:tt = pp mmii|zztt pp zztt pp mmii pp mmii|zz1:tt−1 pp zztt|zz1:tt−1
• Based on the above, we can obtain the probability of the grid state being free
pp mmii|zz1:tt = pp mmii|zztt pp zztt pp mmii pp mmii|zz1:tt−1 pp zztt|zz1:tt−1
update rule Bayesian Filter

Occupancy Gird Map
 Divide Two Update Rules
pp mmii|zz1:tt
pp mmii|zz1:tt
=
pp mmii|zztt pp zztt
pp mmii
pp mmii|zz1:tt−1
pp zztt|zz1:tt−1
pp mmii|zztt pp zztt
pp mmii
pp mmii|zz1:tt−1
pp zztt|zz1:tt−1
pp mmii|zz1:tt
pp mmii|zz1:tt
= pp mmii|zztt pp mmii|zz1:tt−1 pp mmii
pp mmii|zztt pp mmii|zz1:tt−1 pp mmii
pp mmii|zz1:tt
pp mmii|zz1:tt
= pp mmii|zztt
pp mmii|zztt
pp mmii
pp mmii
pp mmii|zz1:tt−1
pp mmii|zz1:tt−1
recursive

Occupancy Gird Map
 Use log Function
log pp mmii|zz1:tt
pp mmii|zz1:tt
= log pp mmii|zztt
pp mmii|zztt
pp mmii
pp mmii
pp mmii|zz1:tt−1
pp mmii|zz1:tt−1
For simplicity, we write it as lltt mmii
lltt mmii = log pp mmii|zztt pp mmii|zztt − log pp mmii pp mmii + lltt−1 mmii
The grid state prior, we
denote it as ll0 mmii

Occupancy Gird Map
 Recursive Update
• The equation the grid mmii ’s state updated recursively from observations zz are
where
pp zztt|mmii is sensor model,
pp mmii|zztt is inverse sensor model.
lltt mmii = log pp mmii|zztt pp mmii|zztt − ll0 mmii + lltt−1 mmii

Occupancy Gird Map
 Inverse Sensor Model
• Inverse sensor model specifies a distribution over the (binary) state variable as a function
of the measurement zztt .
• Expansion based on Bayes Formula
pp mmii|zztt = pp zztt|mmii pp mmii pp(zztt)
pp mmii|zztt = pp zztt|mmii pp mmii pp(zztt)

Occupancy Gird Map
• Substitute the formula on the previous page into the incremental term of the recursive
update formula,
• recursive update formula : lltt mmii = log pp mmii|zztt pp mmii|zztt − ll0 mmii + lltt−1 mmii
• We can get incremental term
log pp mmii|zztt
pp mmii|zztt
= log
pp zztt|mmii pp mmii
pp(zztt)
pp zztt|mmii pp mmii
pp(zztt)
= log pp zztt|mmii pp mmii
pp zztt|mmii pp mmii
= log pp zztt|mmii
pp zztt|mmii
+ log pp mmii
pp mmii
The grid state prior, we
denote as ll0 mmii
 Recursive Update

Occupancy Gird Map
• Substitute the formula on the previous page into the incremental term of the recursive
update formula,
• recursive update formula : lltt mmii = log pp mmii|zztt pp mmii|zztt − ll0 mmii + lltt−1 mmii
• We can get
log pp mmii|zztt
pp mmii|zztt
= log pp zztt|mmii
pp zztt|mmii
+ ll0 mmii
• New recursive update formula :
lltt mmii = log pp zztt|mmii pp zztt|mmii + lltt−1 mmii
sensor model
 Recursive Update

Occupancy Gird Map
Recall the previous notion definition:
• The probability of the grid state being occupied: pp mmii = 1 , called  pp mmii
• The probability of the grid state being free : pp mmii = 0 , called pp mmii
• so
pp zztt|mmii
pp zztt|mmii
= pp zztt|mmii = 1 pp zztt|mmii = 0
 Recursive Update

Occupancy Gird Map
•
pp zztt|mmii=1
pp zztt|mmii=0 only has two cases based on the observation.
• �
the grid is observed as free: log
pp zztt=0|mmii=1
pp zztt=0|mmii=0
the grid is observed as occupancy: log
pp zztt=1|mmii=1
pp zztt=1|mmii=0
• We assume that there will be no change in the sensor model during mapping, so the above
two terms are fixed values. After the above derivation, updating the state of a grid only
requires simple addition and subtraction according to the following recursive formula
lltt mmii = log pp zztt|mmii pp zztt|mmii + lltt−1 mmii
 Recursive Update

Occupancy Gird Map
• Recall the definition of lltt mmii
lltt mmii = log pp mmii|zz1:tt pp mmii|zz1:tt = log pp mmii|zz1:tt 1 − pp mmii|zz1:tt
• We analysis the function
ff xx = log xx 1 − xx
ff xx can map the independent variable from
(0,1) monotonically to −∞, +∞ of the range.
 Supplementary Knowledge

Occupancy Gird Map
• Occupancy grid map divides the map into separate grids.
• Inside each grid is a binary random variable to estimate whether the grid is occupied or free.
• Each grid is a binary Bayesian filter.
• This method can be easily used in the mapping of sensors with known sensor posture but
noisy observation data.
• The log function is introduced to update the grid state, which only needs addition and
subtraction calculation.

Occupancy Gird Map
Map noise is reduced obviously
 2D-Lidar

Occupancy Gird Map
The map, which was incorrect due to the noise of the original
observation data, was updated to the correct state after
multiple observations.
 Depth Camera

Occupancy Gird Map
3D-Lidar SLAM scorll occupancy grid map
 3D-Lidar

Euclidean Signed Distance Field[1]
[1] *Felzenszwalb, Pedro F., and Daniel P. Huttenlocher. "Distance transforms of sampled functions." Theory of computing 8.1 (2012): 415-428.

ESDF
 Map Comparison
Left:      Occupancy representation,  where each cell is either labelled as occupied or free.
Right:    ESDF, which represents the Euclidean distance to the surface at each cell.

ESDF
• Euclidean Signed Distance Field is a grid map that stores the distance to the nearest
obstacle in each grid.

ESDF
 Classic Frameworks
• ESDF incremental update from grid map
• ESDF incremental update from TSDF
• ESDF generation in batch from grid map
Improved Updating of Euclidean Distance
Maps and Voronoi Diagrams[1]
FIESTA[2]
Voxblox[3]
The Chapter 2 of Distance Transforms of
Sampled Functions[4]
[1] Lau, Boris, Christoph Sprunk, and Wolfram Burgard. "Improved updating of Euclidean distance maps and Voronoi diagrams." 2010 IEEE/RSJ International
Conference on Intelligent Robots and Systems. IEEE, 2010.
[2] Han, Luxin, et al. "Fiesta: Fast incremental euclidean distance fields for online motion planning of aerial robots." 2019 IEEE/RSJ International Conference on
Intelligent Robots and Systems (IROS). IEEE, 2019.
[3] Oleynikova, Helen, et al. "Voxblox: Incremental 3d euclidean signed distance fields for on-board mav planning." 2017 IEEE/RSJ International Conference on
Intelligent Robots and Systems (IROS). IEEE, 2017.
[4] *Felzenszwalb, Pedro F., and Daniel P. Huttenlocher. "Distance transforms of sampled functions." Theory of computing 8.1 (2012): 415-428.

ESDF
 Generation in Batch
The basic idea:

ESDF
 One Dimension Case
One Dimension Grid Map
Squared
Euclidean
distance
Free Occupied
DD pp = min
oo∈GG
(pp − oo)2
DD pp : obstacle  distance of grid
pp in one dimension
oo ∈ GG: obstacle(oo) in the grid
map(GG) that is closest to pp

ESDF
 General Form
DD pp = min
qq∈GG
(pp − qq)2+ff(qq)
DD pp : distance value of grid pp
qq ∈ GG: grid(qq) in the grid map(GG)
ff(qq): sampled function of qq
• Note that any two parabolas defining the
distance transform intersect at exactly one point
• Simple algebra yields the horizontal position of
the intersection between the parabola coming
from grid position qq and the one from pp as
ss = (pp2 + ff pp ) − (qq2 + ff qq ) 2(pp − qq)

ESDF
 General Form

ESDF
 Arbitrary Dimensions
• The two dimensional distance transform under the squared Euclidean distance is given by
DDff xx, yy = min xx′,yy′ (xx − xx′)2+(yy − yy′)2+ff(xx′, yy′)
• The first term does not depend on yy′ so we can rewrite this equation as
DDff xx, yy = min xx′ (xx − xx′)2 + min xx′,yy′ (yy − yy′)2+ff(xx′, yy′)
DDff xx, yy = min xx′ { (xx − xx′)2+DDff|xx′ xx′, yy }

ESDF
 Arbitrary Dimensions
52 ∞2 ∞2 ∞2 32 32 ∞2 12 52 62
42 ∞2 ∞2 ∞2 22 22 ∞2 02 42 52
32 ∞2 ∞2 ∞2 12 12 ∞2 12 32 42
22 ∞2 ∞2 ∞2 02 02 ∞2 22 22 32
12 ∞2 ∞2 ∞2 12 12 ∞2 32 12 22
02 ∞2 ∞2 ∞2 22 22 ∞2 42 02 12
12 ∞2 ∞2 ∞2 32 32 ∞2 52 12 02
0
One Dimension Case

ESDF
52 ∞2 ∞2 ∞2 32 32 ∞2 12 52 62
42 ∞2 ∞2 ∞2 22 22 ∞2 02 42 52
32 ∞2 ∞2 ∞2 12 12 ∞2 12 32 42
22 ∞2 ∞2 ∞2 02 02 ∞2 22 22 32
12 ∞2 ∞2 ∞2 12 12 ∞2 32 12 22
02 ∞2 ∞2 ∞2 22 22 ∞2 42 02 12
12 ∞2 ∞2 ∞2 32 32 ∞2 52 12 02
DD xx = min
xx′ (xx − xx′)2+ff(xx′)
One Dimension Case
52 ∞2 ∞2 ∞2 32 32 ∞2 12 52 62
42 ∞2 ∞2 ∞2 22 22 ∞2 02 42 52
32 ∞2 ∞2 ∞2 12 12 ∞2 12 32 42
22 ∞2 ∞2 ∞2 02 02 ∞2 22 22 32
12 ∞2 ∞2 ∞2 12 12 ∞2 32 12 22
02 ∞2 ∞2 ∞2 22 22 ∞2 42 02 12
12 ∞2 ∞2 ∞2 32 32 ∞2 52 12 02
 Arbitrary Dimensions

12 ∞2 ∞2 ∞2 12 12 ∞2 32 12 22
02 ∞2 ∞2 ∞2 22 22 ∞2 42 02 12
12 ∞2 ∞2 ∞2 32 32 ∞2 52 12 02
12
+ 02
12
+ 12
02
+ 22
12
+ 12
12
+ 02
12
+ 12
12
+ 12
12
+ 12
12
+ 02
12
+ 12
02
+ 02
02
+ 12
02
+ 22
22
+ 12
22
+ 02
22
+ 02
02
+ 22
02
+ 12
02
+ 02
12
+ 02
12
+ 02
12
+ 12
12
+ 22
12
+ 32
32
+ 02
32
+ 02
12
+ 22
12
+ 1
12
+ 02
02
+ 02
ESDF
DD xx = min
xx′ (xx − xx′)2+ff(xx′)
One Dimension Case
 Arbitrary Dimensions

ESDF
 Signed

ESDF
 Signed

ESDF
 Signed

ESDF
 Linear Interpolation
AA BBPP
PP = AA + BB − AA tt = AA 1 − tt + BB
AABB 2 = 1 and tt ∈ [0,1]
 Bilinear Interpolation
tt
xx
yy
xx
CC1 CC2
CC3 CC4
PP1
PP2
PP
ttxx ttyy
PP1 = LL(CC1, CC2, ttxx)
PP2 = LL(CC3, CC4, ttxx)
PP = LL(PP1, PP2, ttyy)
Denote as LL(AA, BB, tt)

ESDF
 Trilinear Interpolation
aa = LL(CC010, CC110, ttxx)
bb = LL(CC000, CC100, ttxx)
cc = LL(CC011, CC111, ttxx)
dd = LL(CC001, CC101, ttxx)
ee = LL(bb, aa, ttyy)
ff = LL(dd, cc, ttyy)
gg = LL(ee, ff, ttzz)
yy
xx
CC000 CC100
CC010
CC101
CC011 CC111
CC001
CC110
zz
gg
ttxx
aa
bb
cc
dd
ttyy
ee
ffttzz

ESDF
 Gradient ggggaaddzz = ff − ee ∆
ggggaaddxx aa = CC110 − CC010 ∆ , ggggaaddxx(bb) = CC100 − CC000 ∆
ggggaaddxx cc = CC111 − CC011 ∆ , ggggaaddxx(dd) = CC101 − CC001 ∆
ggggaaddxx ee = LL ggggaaddxx bb , ggggaaddxx aa , ttyy
ggggaaddxx(ff) = LL(ggggaaddxx(dd), ggggaaddxx(cc), ttyy)
ggggaaddxx gg = LL ggggaaddxx ee , ggggaaddxx ff , ttzz
ggggaaddyy ee = aa − bb ∆ , ggggaaddyy(ff) = cc − dd ∆
ggggaaddyy gg = LL ggggaaddyy ee , ggggaaddyy ff , ttzz
yy
xx
CC000 CC100
CC010
CC101
CC011 CC111
CC001
CC110
zz
gg
ttxx
aa
bb
cc
dd
ttyy
ee
ffttzz

Thanks for Listening

## 推荐学习资源

- [Modern Robotics: Mechanics, Planning, and Control](https://modernrobotics.northwestern.edu/)
- [ROS2 Navigation Stack 文档](https://navigation.ros.org/)
- [Peter Corke Robotics Toolbox](https://petercorke.com/toolboxes/robotics-toolbox/)

## 关联技能点

→ `path-planning`、`slam`、`zmp`、`mpc`、`quadruped-rl`、`humanoid-wholebody`

