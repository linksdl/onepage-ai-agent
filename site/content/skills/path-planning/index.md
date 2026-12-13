+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "路径规划"
skill_id = "path-planning"
level = "基础"
status = "planned"
date = "2026-12-13"
updated = "2026-12-14"
updated_at = "2026-12-14 00:09"
version = 7
description = "路径规划：图搜索（Dijkstra/A*/D*）、采样规划（RRT/RRT*/PRM）、反应式避障（DWA/势场），含算法对比、A* 代码与面试追问链。"
math = true
+++

# path-planning

> **等级**：基础 ｜ **子领域**：规划与控制 ｜ **技能 ID**：`path-planning`

## 技能概述

路径规划回答"机器人/车如何从起点到终点且避开障碍"。三类主流方法：图搜索（栅格/图上找最短路，Dijkstra/A*/D*）、采样规划（高维连续空间随机采样，RRT/PRM）、反应式避障（局部实时，DWA/人工势场）。规划要考虑非完整约束、动力学可行与实时性。

```mermaid
flowchart TD
    A[环境地图 + 起终点] --> B{空间维度}
    B -->|低维栅格| C[图搜索<br/>Dijkstra/A*/D*]
    B -->|高维连续| D[采样规划<br/>RRT/RRT*/PRM]
    B -->|局部实时| E[反应式<br/>DWA/势场]
    C & D --> F[全局路径]
    E --> G[局部避障]
    F & G --> H[平滑/时间参数化 → 跟踪控制]
```

## 图搜索

- **Dijkstra**：无启发、保证最短路、O(E log V)。
- **A***：加启发 f(n)=g(n)+h(n)，h 可采纳（不高估）则最优；启发越强越快。
- **D***：动态环境增量重规划，环境变化时局部修复而非重算。

## 采样规划

- **RRT**：随机树快速扩展，概率完备但路径不优。
- **RRT***：父节点重选 + 重连线，渐近最优。
- **PRM**：先建 roadmap 再查询，适合多查询场景。

## 反应式避障

- **人工势场**：目标吸引、障碍排斥，简单但易陷局部极小。
- **DWA**：在速度空间采样可行轨迹，按目标/障碍/速度打分选最优，局部实时避障。

## 方法对比

| 方法 | 空间 | 最优性 | 实时性 | 适用 |
|---|---|---|---|---|
| Dijkstra | 图 | 最优 | 中 | 小图 |
| A* | 图 | 最优(可采纳h) | 快 | 栅格/拓扑 |
| D* | 图 | 增量最优 | 快 | 动态环境 |
| RRT* | 连续高维 | 渐近最优 | 中 | 机械臂 |
| DWA | 速度空间 | 局部最优 | 很快 | 局部避障 |

## 代码：A* 骨架

```python
import heapq
def astar(grid, start, goal, heuristic):
    open_set = [(heuristic(start), 0, start)]
    g = {start: 0}; parent = {}
    while open_set:
        _, cost, cur = heapq.heappop(open_set)
        if cur == goal:
            path=[]
            while cur in parent: path.append(cur); cur=parent[cur]
            return path[::-1]
        for nb in neighbors(grid, cur):
            ng = cost + 1
            if ng < g.get(nb, float('inf')):
                g[nb]=ng; parent[nb]=cur
                heapq.heappush(open_set,(ng+heuristic(nb),ng,nb))
    return None
```

## 面试追问链

- **Q：A* 和 Dijkstra 的区别？** → Dijkstra 只看已走代价 g，无差别扩展；A* 加启发 h 优先扩展更可能通向目标的节点。
- **Q：A* 的启发函数要满足什么？** → 可采纳性（不高估真实代价）保证最优；曼哈顿/欧氏距离在栅格下常用。
- **Q：RRT 为什么适合高维？** → 不需离散化整个空间，随机采样快速覆盖，避开维度灾难。
- **Q：势场法的局部极小问题？** → 吸引力与排斥力平衡处梯度为 0 卡住；用随机扰动/全局规划引导缓解。
- **Q：DWA 的核心思想？** → 在速度(v,ω)空间采样可行轨迹，按目标对齐/障碍距离/速度打分选最优速度命令。

<!-- course-full-migration:autodrive:规划控制理论-实战课程-fc95f9da -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20230718-规划控制理论&实战课程-ok · 2.2 -基于采样的规划算法

Sampling-based Planning Methods
自动驾驶之心

Outline
• Sampling-based Planning Overview
• Probabilistic Roadmap (PRM)
• Rapidly-exploring Random Tree (RRT)
• Optimal Rapidly-exploring Random Tree (RRT*)
• Case Study
• CL-RRT (MIT’s method for the 2007 DARPA Urban Challenge)
自动驾驶之心

Sampling Based Planning
General Recipe
• Seed the graph
• Sample a new node
• Choose which other nodes to connect with
• Choose which edges to add and remove
PRM
RRT*
自动驾驶之心

Probabilistic Roadmap (PRM)
自动驾驶之心

Probabilistic Roadmap (PRM)
• Basic idea
• Learning(Preprocess) Phase
• Sample dense enough points in configuration
space randomly.
• Connect nearby points if they can be reached
from each other.
• Query Phase
• Search path from start to goal in the graph.
自动驾驶之心

Probabilistic Roadmap (PRM)
• Poses are sampled by picking coordinates at random• Configuration space
(a) (b)
自动驾驶之心

Probabilistic Roadmap (PRM)
(c) (d)
• Sample dense enough points to learn the map structure • Perform collision check on the sampled poses
自动驾驶之心

Probabilistic Roadmap (PRM)
(e) (f)
• Only sampled poses in the free space are retained,
call them milestones
• Each milestone is connected to its nearest neighbors by a local
planner (straight line here)
自动驾驶之心

Probabilistic Roadmap (PRM)
(g) (h)
• The collision-free connections are retained as edges to
construct the graph• Delete the collision connections
自动驾驶之心

Probabilistic Roadmap (PRM)
(i) (j)
• Apply graph search algorithms(Dijkstra, A*, ...) to find the
optimal path in the roadmap
• Add the start and goal configurations to the graph
自动驾驶之心

Probabilistic Roadmap (PRM)
自动驾驶之心

Probabilistic Roadmap (PRM)
Choose which other nodes to connect with ?
• k-Nearest PRM
• Choose the nearest k neighbors to the vertex under consideration
• Bounded-degree PRM
• Impose an upper boundary k on the  cardinality of near nodes set
• Variable-radius PRM
• Make the connection radius r a function of n, as opposed to a fixed parameter.
自动驾驶之心

PRM Variant
PRM* --- An example of Variable-radius PRM
自动驾驶之心

PRM Summary
• Pros
• Probabilistically complete: i.e., if run for long enough(sample dense enough), the
graph will contain a solution path if one exists.
• Cons
• Construct graph over entire state space, which might be unnecessarily expensive
when what’s needed is connecting specific start and goal.
• Using straight line to connect the sampled configurations does not conform to the
vehicle kinematics constraints.
自动驾驶之心

Rapidly-exploring Random Tree (RRT)
自动驾驶之心

• Basic idea
• Build a tree with root at the start pose through
random sampling.
• It’s much more efficient than PRM if we only
need a single query.
Rapidly-exploring Random Tree (RRT)
自动驾驶之心

RRT
xnearest
xrand
xnew
自动驾驶之心

RRT
xnearest
xrandxnew
自动驾驶之心

RRT
自动驾驶之心

RRT Summary
• Pros
• It’s much more efficient than PRM if we only need a single query
from start to the goal.
• Cons
• Do not satisfy probability completeness, it only connects to the
nearest nodes.
自动驾驶之心

Rapidly-exploring Random Graph (RRG)
• Basic idea
• Don’t just connect xnew to xnearest
• Attempt to connect to every vertex within a radius
• A variant version of RRT, make it probability complete
自动驾驶之心

Kinematic-based RRT
• Basic idea
• Using kinematic-based method to steer
between two nodes.
https://github.com/jhan15/dubins_path_planning
自动驾驶之心

Optimal Rapidly-exploring Random Tree (RRT*)
自动驾驶之心

Optimal Rapidly-exploring Random Tree (RRT*)
• Basic idea
• Compare to RRG Algorithm, maintaining a tree structure rather than a
graph, which means removing "redundant" edges from graph.
• Compare to RRT Algorithm, adding the "rewire" process to ensure that
vertices are reached through a minimum-cost path
自动驾驶之心

RRT*
自动驾驶之心

RRT*
xnew
Xnear
xmin
自动驾驶之心

RRT*
xnew
Xnear
xmin
自动驾驶之心

RRT*
xnew
Xnear
xmin
xnew
Xnear
xmin
The process of rewiring
自动驾驶之心

Case Study in Urban Autonomous Driving
自动驾驶之心

Closed-loop RRT (CL-RRT)
• The Method of MIT’s entry for the 2007 DARPA Urban Challenge
• Basic idea
• In contrast to the standard RRT, which samples
the input to the vehicle, CL-RRT samples the
input to the controller.
• The dynamically feasible trajectory is obtained by
running a forward simulation.
• For urban scenarios, optimize some algorithm
strategies, such as sampling strategy, node
selection strategy, etc.
MIT's "Talos" robocar
自动驾驶之心

Closed-loop RRT (CL-RRT)
• Simple Controllers
• Steering Controller
• Pure-Pursuit Controller
• Speed Controller
• PI Controller
自动驾驶之心

Closed-loop RRT (CL-RRT)
• The Method of MIT’s entry for the 2007 DARPA Urban Challenge
Take a sample
Select the best node to
connect from
Connect the sample to
the selected node
Evaluate trajectory feasibility
Evaluate the cost-to-go for
each added node, which is
used when choosing the
best trajectory to execute
自动驾驶之心

Closed-loop RRT (CL-RRT)
• nr and nθ are random variables that have Gaussian distributions.
• σr is the standard deviation in the radial direction.
• σθ is the standard deviation in the circumferential direction.
• Changing these parameters according to the vehicle location and
the rules of the road.
• Sampling Strategies
自动驾驶之心

Closed-loop RRT (CL-RRT)
• Node Selection Strategy
• RRT attempts to connect the sample to the closest node
in the tree. An extension is required when RRT is applied
to a vehicle with limited turning capability.
• The CL-RRT algorithm uses the length of the Dubins path
between a node and the sample as distance metric.
自动驾驶之心

Closed-loop RRT (CL-RRT)
• Node Selection Strategy
• Dubins path refers to the shortest curve that connects two points in the two-dimensional
Euclidean plane with a constraint on the curvature of the path and with prescribed initial
and terminal tangents to the path.
自动驾驶之心

Closed-loop RRT (CL-RRT)
自动驾驶之心

Closed-loop RRT (CL-RRT)
(c)  Planning of a U-turn maneuver.
自动驾驶之心

References
1. Karaman S, Frazzoli E. Sampling-based algorithms for optimal motion planning[J]. The
international journal of robotics research, 2011, 30(7): 846-894.
2. http://freicar.informatik.uni-freiburg.de/static/pdfs/MotionPlanning.pdf
3. CS 287 Advanced Robotics Lecture 9: Motion Planning
4. http://motion.cs.illinois.edu/RoboticSystems/MotionPlanningHigherDimensions.html
5. https://www.ccs.neu.edu/home/rplatt/cs5335_spring2019/slides/prm_rrt.pdf
6. Kuwata Y, Teo J, Fiore G, et al. Real-time motion planning with applications to autonomous
urban driving[J]. IEEE Transactions on control systems technology, 2009, 17(5): 1105-1118.
7. Kuwata Y, Fiore G A, Teo J, et al. Motion planning for urban driving using RRT[C]//2008
IEEE/RSJ International Conference on Intelligent Robots and Systems. IEEE, 2008: 1681-1686.
8. https://www.cnblogs.com/-wenli/p/11848076.html
自动驾驶之心

Thanks
自动驾驶之心

<!-- course-full-migration:autodrive:规划控制理论-实战课程-31224738 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20230718-规划控制理论&实战课程-ok · 2.3 -基于车辆运动学的规划算法

Kinematics-based Planning Methods
自动驾驶之心

Outline
• Bicycle Model
• Motion Primitive Generation
• Dubins Curve and Reeds Shepp Curve
• Polynomial Curve
• Spiral Curve
• Case Study
• Forward Kinematics Method: Hybrid A*
• Inverse Kinematics Method: State Lattice Planning
• Comparison of Forward and Inverse Kinematics Methods
自动驾驶之心

Kinematics Model
自动驾驶之心

Bicycle Model
4 wheel kinematic model 2 wheel kinematic model (shown in green)
自动驾驶之心

Bicycle Model
Basic assumptions
• The vehicle is operating in a 2D plane.
• Assume the no-slip condition
• there is no lateral/longitudinal slip in the tyres so we can assume the velocity of the
wheel acts in the same direction that the wheel is facing in.
Difference reference points used to derive the state space equations
自动驾驶之心

Bicycle Model
• Rear-axle reference
The rear axle reference point
自动驾驶之心

Bicycle Model
• Front-axle reference
The front axle reference point
自动驾驶之心

Bicycle Model
• Centre of mass reference
The centre of mass reference point
自动驾驶之心

Bicycle Model
• Forward Simulation
• Using the steering angle as an input can cause the steering
angle to change instantaneously.
• It is more correct to use the rate of change of the steering angle
φ = ሶζ as an input to the model.
• Discretize the model and generate next state given input v, φ .
自动驾驶之心

Motion Primitive Generation
自动驾驶之心

Dubins Curve
Dubins curve
• u is chosen from the interval U = −tanφmax, tanφmax
• For simplicity, assume that tanφ = 1 ,The following
results also hold for any φ ∈ (0,π/2)
• The task is to minimize the length of this curve as the car
travels between any qI and qG.
• Since the speed is constant, the system can be simplified
自动驾驶之心

Dubins Curve
• between any two configurations, the shortest path for the Dubins car can always be expressed as a
combination of no more than three motion primitives.
• Dubins showed that only these six words are possibly optimal.
• The shortest path between any two configurations can always be characterized by one of these words.
These are called the Dubins curves.
The three motion primitives
自动驾驶之心

Dubins Curve
• For L or R: the subscript denotes the total amount of rotation that accumulates during the
application of the primitive.
• For S: the subscript denotes the total distance traveled.
• β must be greater than π (if it is less, then some other word becomes optimal).
自动驾驶之心

Dubins Curve
• For a given qI and qG , two problems remain
• Which of the six words in yields the shortest path?
• What are the values of the subscripts α, β, γ, d?
https://gieseanw.wordpress.com/2012/10/21/a-comprehensive-step-by-step-tutorial-to-computing-dubins-paths/
自动驾驶之心

Reeds Shepp Curve
• The only difference in comparison to the Dubins car is
that travel in the reverse direction is allowed.
• u1 selects the gear, u2 selects the direction
• u1 ∈ −1, 1 , u2 ∈ −tanφmax, tanφmax . For simplicity,
u2 ∈ −1, 1 ,applying for any φ ∈ (0,π/2)
自动驾驶之心

Reeds Shepp Curve
• Reeds and shepp proved that there are no more than 48 different words that
describe the shortest paths for the Reeds-Shepp car.
The 48 curves of Reeds and SheppAn example of Rα+Lβ −Rγ+
自动驾驶之心

Polynomial Curve
自动驾驶之心

• Assume a one-dimensional motion x t at time t is formulated as the
quintic polynomials.
• Start and end state are given as boundary conditions.
(xs, vs, as) (xe, ve, ae)
t
x
0 T
Quintic Polynomial Solver
自动驾驶之心

Quintic Polynomial Solver
• Assume a one-dimensional motion x t at time t is formulated as the quintic
polynomials.
• When t = 0 :
• Solve the linear equation Ax = b to get a3, a4, a5
• When t = T :
自动驾驶之心

• Using quintic polynomials to represent longitudinal
and lateral movement.
• Combining lateral and longitudinal trajectories.
• Choosing the best strategy.
Generation of lateral movement
Generation of longitudinal movement
Resulting trajectory set in global coordinates
Werling M, Ziegler J, Kammel S, et al. Optimal trajectory generation for dynamic street scenarios in a frenet frame
Quintic Polynomial Application
自动驾驶之心

Werling M, Ziegler J, Kammel S, et al. Optimal trajectory generation for dynamic street scenarios in a frenet frame
Quintic Polynomial Application
sinitial, ሶsinitial, ሷsinitial
send, ሶsend, ሷsend
linitial, ሶlinitial, ሷlinitial
lend, ሶlend, ሷlend
Quintic
Polynomial
Solver
Quintic
Polynomial
Solver
T
T
aos
a1 s
a2 s
a3 s
a4 s
a5 s
aol
a1 l
a2 l
a3 l
a4 l
a5 l
Longitudinal Trajectory
Lateral Trajectory
自动驾驶之心

Quintic Polynomial Application
linitial, ሶlinitial, ሷlinitial
lend, ሶlend, ሷlend
Quintic
Polynomial
Solver
S
Lateral Path
aol
a1 l
a2 l
a3 l
a4 l
a5 l Arclength parameterized path generation
自动驾驶之心

• Generate state lattice path set using quintic polynomial
Quintic Polynomial Application
自动驾驶之心

Spiral Curve
自动驾驶之心

Cubic Spiral Curve
xo, yo, θo, ko
xf, yf, θf, kf
• Spiral curve is defined by their curvature as a function of
arclength.
• Cubic polynomial spiral
Path boundary value problem
• Use a simple point kinematics here
自动驾驶之心

Cubic Spiral Curve
• There is no closed-form solution of the position of the spiral. the formulation of x(s), y(s) is a
Fresnel integral.
• We should use numerical methods to evaluate the Fresnel integral
• A commonly used method is Simpson’s method
自动驾驶之心

Simpson’s Method
• Simpson's Rule is a numerical method that approximates the value of
a definite integral by using quadratic functions.
Simpson's rule can be derived by approximating the integrand f(x) (in blue)
by the quadratic interpolant P(x) (in red).
Basic Idea
自动驾驶之心

Simpson’s Method
•
•
•
•
自动驾驶之心

Simpson’s Method
• Simpson’s method is more precise than other simpler numerical
methods, such as midpoint and trapezoidal rules.
• The division interval n determines the accuracy and efficiency of
integral evaluation.
• As n increases, we get a more accurate approximation.
• As n increases, we have a heavier computational burden.
An animation showing how Simpson's rule approximates the function
with a parabola and the reduction in error with decreased step size
自动驾驶之心

Simpson’s Method
• An example for applying Simpson’s method with n = 8
• θ s has a closed-form solution, substituting it to Simpson’s method can get the
approximation of x(s) and y(s)
自动驾驶之心

Cubic Spiral Curve
• p0, ... , p3 corresponds to curvature at 4 points equally spaced
along the whole path
• Parameter Remapping
• sf corresponds to the total arclength of the path
• The resulting polynomials are :
p0 = k(0)
p1 = k(sf/3)
p2 = k(2sf/3)
p3 = k(sf)
自动驾驶之心

Cubic Spiral Curve
• Parameter Remapping
p0 = k(0)
p1 = k(sf/3)
p2 = k(2sf/3)
p3 = k(sf)
• p0 and p3 corresponds to the initial and end state, which are
given, reducing dimensionality.
• The remapped formulation p0 + p1s + p2s2 + p3s3 ensures
that the pi are close in magnitude, adding numerical stability
to the optimization.
Why do parameter remapping?
自动驾驶之心

Cubic Spiral Curve
• Using Shooting Method to Solve Parameters
xp sf = [xp sf , yp sf , θp (sf)] p = [p1, p2, sf]
• The objective is that
xdes − xp sf = 0
• With the Jacobian we use Newton’s method for rootfinding to generate a sequence
of estimates {pi} for p which causes xp sf to equal xdes
自动驾驶之心

Newton’s Method for Root Finding
Intuitive understanding of Newton's method iterative process
自动驾驶之心

Newton’s Method for Root Finding
• Start with an initial guess, then to approximate the function by its tangent line,
and finally to compute the x-intercept of this tangent line.
• This x-intercept will typically be a better approximation to the original function's
root than the first guess, iterate until a solution is found
• The iterative formula is :
Basic Idea
自动驾驶之心

Cubic Spiral Curve
xp sf = [xp sf , yp sf , θp (sf)] p = [p1, p2, sf]
• With the Jacobian we use Newton’s method for rootfinding to generate a sequence
of estimates {pi} for p which causes xp sf to equal xdes
• The initial guess p0 choosing strategy
• Obtained from a precomputed look-up table.
• Derived for a similarly situated pair of endpoints from the previous planning cycle.
Motion planning for autonomous driving with a conformal spatiotemporal lattice. McNaughton M, Urmson C, Dolan J M, et al.
自动驾驶之心

Spiral Curve Summary
• Cubic spiral curve definition
• Simpson’s method to evaluate the position of the spiral curve.
• Why and how to do parameter remapping
• Newton’s method to solve root finding problem
• Use Newton’s method to solve spiral path parameters
• The Initial guess choosing strategy
自动驾驶之心

Case Study
自动驾驶之心

Hybrid A*
自动驾驶之心

Hybrid A*
自动驾驶之心
• Construct state graph sampled from control space.
• Using grid map to prune some nodes to reduce the size of the graph.
• Using A*-like method to search the path from state graph.
Basic Idea
state graph sampled from control space

Hybrid A*
自动驾驶之心
Graphical comparison of search algorithms
• A* associates costs with centers of cells and only visits states that correspond to
grid-cell centers.
• Hybrid A* associates a continuous state with each cell and the score of the cell is
the cost of its associated continuous state.
Practical search techniques in path planning for autonomous driving. Dolgov D, Thrun S, Montemerlo M, et al.

Hybrid A* Algorithm Flow
自动驾驶之心
Algorithm Astar (G, start) :
• let open_list be priority queue
• g[start] := 0
• f[start] := g[start] + h[start]
• open_list.push(start, f[start])
• while (open_list is not empty) :
• current := open_list.pop()
• mark current as visited
• if current is the goal :
• return current
• for all unvisited neighbours next of current in Graph G :
• next_cost := g[current] + cost(current, next)
• if next is not in open_list:
• open_list.push(next, next_cost + h[next])
• else:
• if g[next] > next_cost:
• g[next] := next_cost
• f[next] := next_cost + h[next]
• Accumulated cost from start g(n)
• Path length
• Changing driving directions
• The penalty for turning
• ...
• Estimated cost to goal h(n)
• Euclidean/Manhattan distance ?
• Expand neighbors by sampling from control
space and forward simulation.
• Merge continuous-coordinate states that occupy
the same cell in the discretized space.

自动驾驶之心
Heuristic Function Design
• Non-holonomic-without-obstacles
• This heuristic takes the characteristics of the vehicle into account, while
neglecting the environment.
• The estimate is based on the shortest distance of Reeds Shepp Path.
• Holonomic-with-obstacles
• This heuristic neglects the characteristics of the vehicle and only accounts for
obstacles.
• The estimate is based on the shortest distance between the goal node and the
vertex currently being expanded.
Practical search techniques in path planning for autonomous driving. Dolgov D, Thrun S, Montemerlo M, et al.

自动驾驶之心
Heuristic Function Design
Practical search techniques in path planning for autonomous driving. Dolgov D, Thrun S, Montemerlo M, et al.
a) Euclidean distance heuristic
b) The non-holonomic-without-obstacles heuristic
c) The non-holonomic-without-obstacles heuristic
d) Combining the non-holonomic-without-obstacles
and holonomic-with-obstacles

自动驾驶之心
Analytic Expansions
Practical search techniques in path planning for autonomous driving. Dolgov D, Thrun S, Montemerlo M, et al.
• The discretized search will never reach the exact
continuous-coordinate goal state (the accuracy
depends on the resolution of the grid in A*).
• Using Reeds Shepp Path to analytically connect the
current node and goal.
• This approach greatly improves search speed in
envionment with sparse obstacles.

自动驾驶之心
Hierarchical planning
Practical search techniques in path planning for autonomous driving. Dolgov D, Thrun S, Montemerlo M, et al.
• The paths produced by Hybrid A* are often suboptimal
and worthy of further improvement.
• Smooth the Hybrid A* path with conjugate-gradient (CG)
descent method.

Hybrid A*
自动驾驶之心
https://youtu.be/qXZt-B7iUyw

Hybrid A*
自动驾驶之心
https://github.com/karlkurzer/path_planner

State Lattice Planning
自动驾驶之心

State Lattice Planning
自动驾驶之心
• Sample the end states from state space.
• Frenet Frame.
• Cartesian Frame.
• Solve the boundary value problem (BVP) to
get the motion primitives.
• Costing each path.
• Select the best path.
Basic Idea

Conformal Lattice
自动驾驶之心
• The conformal lattice exploits the structured
nature of roads.
• Goal states are sampled laterally offset from the
goal point along the road.
• The conformal lattice can speed up the planning
process while avoiding obstacles.

Sample Goal States
自动驾驶之心
• Goal states are sampled laterally offset from the
goal point along the road.
• The rule of sampling are adjusted based on ego
speed and other factors.

Generate Path Set
自动驾驶之心
• Solve the boundary value problem
• Frenet Frame
• Quintic Polynomial
• ...
• Cartesian Frame
• Cubic Spiral Curve
• ...

Costing and Selection
自动驾驶之心
• Cost Function Design
• Safety
• Jsafety = collision_check()
• Smoothness
• Jsmooth = σi=1 N l′′′i 2
• Centerline Attraction
• Jref = σi=1 N li 2
Jtotal = w1 ∗ Jsafety + w2 ∗ Jsmooth + w3 ∗ Jref

Comparison of Forward and Inverse Kinematics Methods
自动驾驶之心

自动驾驶之心
State space sampling of feasible motions for high‐performance mobile robot navigation in complex environments.
Howard T M, Green C J, Kelly A, et al.
Comparison
Search spaces generated by sampling in control space vs. state space

自动驾驶之心
State space sampling of feasible motions for high‐performance mobile robot navigation in complex environments.
Howard T M, Green C J, Kelly A, et al.
Comparison
• Forward Kinematics Methods (sampling in control space)
• Easy to calculate: given the initial state and control variables, the entire state trajectory
can be obtained by integrating the kinematic/dynamic model.
• Weak goal point guidance: Relying on heuristic function to guide the search process.
• Have a stronger ability to explore the environment.
• Inverse Kinematics Methods (sampling in state space)
• Hard to calculate: need to solve the boundary value problem, which is relatively complex.
• Strong task guidance: Directly generate sampling states towards to the goal.
• Sampling rules need to be carefully designed.

References
1. https://thef1clan.com/2020/09/21/vehicle-dynamics-the-kinematic-bicycle-model/
2. LaValle S M. Planning algorithms[M]. Cambridge university press, 2006.
3. https://gieseanw.wordpress.com/2012/10/21/a-comprehensive-step-by-step-tutorial-to-computing-dubins-paths/
4. https://en.wikipedia.org/wiki/Simpson%27s_rule
5. https://math24.net/simpsons-rule.html
6. https://calcworkshop.com/derivatives/newtons-method/
7. McNaughton M, Urmson C, Dolan J M, et al. Motion planning for autonomous driving with a conformal
spatiotemporal lattice[C]//2011 IEEE International Conference on Robotics and Automation. IEEE, 2011: 4889-4895.
8. Dolgov D, Thrun S, Montemerlo M, et al. Practical search techniques in path planning for autonomous driving[J]. Ann
Arbor, 2008, 1001(48105): 18-80.
9. Dolgov D, Thrun S, Montemerlo M, et al. Path planning for autonomous vehicles in unknown semi-structured
environments[J]. The international journal of robotics research, 2010, 29(5): 485-501.
10. Kurzer K. Path planning in unstructured environments: A real-time hybrid a* implementation for fast and deterministic
path generation for the kth research concept vehicle[J]. 2016.
11. Howard T M, Green C J, Kelly A, et al. State space sampling of feasible motions for high‐performance mobile robot
navigation in complex environments[J]. Journal of Field Robotics, 2008, 25(6‐7): 325-345.
自动驾驶之心

Thanks

<!-- course-full-migration:autodrive:规划控制理论-实战课程-a57e2d47 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20230718-规划控制理论&实战课程-ok · 2.4 -基于优化的规划方法

Optimization-based Planning Methods
自动驾驶之心

Outline
自动驾驶之心
• Fundamentals of Numerical Optimization
• Concept of Optimization
• Unconstrained Optimization
• Quadratic Programming
• Nonlinear Programming
• Case Study
• Path Optimization in Frenet Frame
• State Conversion between Frenet and Cartesian Frame
• Problem Formulation
• Definition of Optimization Variable
• Design of Cost Function
• Design of Constraints

Fundamentals of Numerical Optimization
自动驾驶之心

Concept of Optimization
自动驾驶之心
• General Optimization Problem Formulation

Concept of Optimization
自动驾驶之心
• A simple example

Concept of Optimization
自动驾驶之心
• Global minimum and local minimum

Unconstrained Optimization
自动驾驶之心

Unconstrained Optimization
自动驾驶之心
• Solving unconstrained optimization problem with gradient methods
• Gradient-descent Method
• Newton Method
• Gauss-Newton Method
• Levenberg-Marquardt Method
• .....
• When the function f is differentiable, a necessary condition for x to be a local
minima is ∇f x = 0.

自动驾驶之心
Gradient Methods
General Recipe
• The iterative formula is : x(k+1) = x(k) + α(k)∆x(k), After taking one step, f x k+1 < f x k
• ∆x is descent direction, and α is step length.
• Repeat the iteration steps until the stopping criterion is satisfied.
•
•
•

Line Search
自动驾驶之心
• Exact line search : α = argminα>0f xk + αpk
• Inexact line search :

Backtracking Line Search
自动驾驶之心

Gradient-descent Method
自动驾驶之心
• Gradient-descent methond relies on the fact
that the value of the cost function decreases
fastest in the direction of the negative gradient
(for a differentiable cost function).
• Using an iterative framework, starting from the
starting point x0, each step advances in the
direction of a negative gradient.
Basic Idea

Gradient-descent Method
自动驾驶之心
Gradient descent steps.

Newton Method
自动驾驶之心
Newton's method iterative process
• Step 1 :
• Step 2 :
• Step 3 :
• Step 4 :

Newton Method
自动驾驶之心

Gauss-Newton Method
自动驾驶之心
• The Gauss-Newton method is an optimization algorithm used to minimize a cost function that
can be written as a sum of squares
• Consider the minimization of a vector-valued
function
• The first-order approximation of  F is given by :
• solving the following problem to get δ:
δ = −(JTJ)−1 JTF
• Gauss-Newton search direction is :

Levenberg-Marquardt Method
自动驾驶之心
• For Gauss-Newton, it may occur that the JTJ is a singular matrix or ill condition. At this time, the
stability of the descent direction is poor, leading to the algorithm's divergence.
• LM Method is adjusted between the Gradient descent and the Gauss Newton method through
the effect of parameter λ

Quadratic Programming
自动驾驶之心

Convex Function and Convex Set
自动驾驶之心

Convex Optimization Problem
自动驾驶之心

Convex Optimization Problem
自动驾驶之心
A hierarchy of convex optimization problems. (LP: linear program,
QP: quadratic program, SOCP second-order cone program, SDP:
semidefinite program, CP: cone program.)

Quadratic Optimization (QP)
自动驾驶之心

QP Solver
自动驾驶之心
https://osqp.org/

QP Solver
自动驾驶之心
https://osqp.org/docs/examples/setup-and-solve.html

Nonlinear Programming Problem
自动驾驶之心

Nonlinear Programming Problem
自动驾驶之心
• Both the objective function and the constraints are non-convex.
• Method for solving Nonlinear Programming Problem (NLP)
• Sequential Quadratic Programming (SQP)
• Interior Point Method (IPM)
• .....

Nonlinear Programming Problem
自动驾驶之心
https://coin-or.github.io/Ipopt/INTERFACES.html
• Ipopt (Interior Point Optimizer, pronounced “Eye-Pea-Opt”) is an open source software
package for large-scale nonlinear optimization. It can be used to solve general nonlinear
programming problems of the form.

Case Study
自动驾驶之心

自动驾驶之心
Path Optimization in Frenet Frame

State Conversion between Frenet Frame
and Cartesian Frame
自动驾驶之心

State Definition
自动驾驶之心
• State in Frenet Frame
• s, ሶs, ሷs, l, ሶl, ሷl, l′, l′′
• ሶs =
ds
dt , ሷs =
d ሶs
dt
• ሶl = dl dt , ሷl = d ሶl dt
• l′ = dl ds , l′′ = dl′ ds
• State in Cartesian Frame
• Ԧx, θ, k, v, a
• Ԧx = x, y T
• k =
dθ
ds
• v = ሶԦx 2
• a =
dv
dt

Frenet Frame
自动驾驶之心
• The Frenet–Serret formulas are:
• Assuming the world coordinate system is a plane:
• The curvature is represented as:

State Conversion Formula
自动驾驶之心
• Ԧx = xx, yx T => s, l
• l = (xx − xr)2+(yx − yr)
s
l
xx, yx
xr, yr

State Conversion Formula
自动驾驶之心
• Ԧx = xx, yx, θx, vx T => s, ሶs, l, ሶl, l′
derivative with
respect to t
Frenet
formulas

State Conversion Formula
自动驾驶之心
• Ԧx = xx, yx, θx, vx T => s, ሶs, l, ሶl, l′
derivative with
respect to t
left  multiply
by Tr
T

State Conversion Formula
自动驾驶之心
• Ԧx = xx, yx, θx, kx, vx, ax T => s, ሶs, ሷs, l, l′, l′′
derivative with
respect to s

State Conversion Formula
自动驾驶之心
• Ԧx = xx, yx, θx, kx, vx, ax T => s, ሶs, ሷs, l, l′, l′′

State Conversion Formula
自动驾驶之心
• Cartesian To Frenet
• Frenet To Cartesian

State Conversion Codes
自动驾驶之心
https://github.com/ApolloAuto/apollo/blob/master/modules/common/math/cartesian_frenet_conversion.cc

Path Optimization Formulation
自动驾驶之心

Definition of Optimization Variable
自动驾驶之心
l
l′
l′′
• Discretize the path function l(s) according to the spatial parameter
s to a certain resolution ∆s , and uses these discretized points to
control the shape of the path.
• Use constant third-order derivative terms to connect consecutive
discretized points.

Optimality Modeling
自动驾驶之心
• Collision-free
• Not colliding with obstacles in the environment
• Minimal lateral deviation
• Stay as close to the lane center line as possible without compromising safety
• Minimal lateral movement
• Lateral movements should be as gentle as possible
• Maximal obstacle distance
• Keep clearance to obstacles in the environment

Design of Cost Function
自动驾驶之心
Discretization

Design of Constraints
自动驾驶之心
l
l′
l′′
• Continuity constraints

Design of Constraints
自动驾驶之心
• Initial state constraint
l′min ≤ l′i ≤ l′max
l0 = linitial
l0 ′ = l′initial
l0 ′′ = l′′initial
• State constraints
l′′min ≤ l′′i ≤ l′′max
l′′′min ≤ l′′i+1 − l′′i ∆s ≤ l′′′max
li B min ≤ li ≤ li B max

Design of Constraints
自动驾驶之心
• Maximum curvature constraint
• Make the following assumptions
• The vehicle is nearly parallel to the driving guide line, ∆θ ≈ 0.
• The lateral acceleration l′′ is small (in the order of 0.01), l′′ ≈ 0.
• k is approximated as follows:

Problem Formulation
自动驾驶之心
minimize
subject to:
l0 = linitial
l0 ′ = l′initial
l0 ′′ = l′′initial
l′min ≤ l′i ≤ l′max
l′′min ≤ l′′i ≤ l′′max
l′′′min ≤ l′′i+1 − l′′i ∆s ≤ l′′′max
li B min ≤ li ≤ li B max
tan αmax ∗ kr ∗ li − tan αmax + kr ∗ L ≤ 0

Solve by OSQP
自动驾驶之心
• To use OSQP, we only need to fill in the Matrix and Vector (P/q/A/l/u)
of the optimization problem

自动驾驶之心
P1
P2
P3
P4
Solve by OSQP
• Give a simple example with four points P1, P2, P3, P4
• Optimization variable x is

自动驾驶之心
Solve by OSQP

自动驾驶之心
Solve by OSQP

自动驾驶之心Solve by OSQP
• Initial state constraints
Al u

自动驾驶之心Solve by OSQP
• l boundary constraints
• l′ state constraints
• l′′ state constraints
• l′′′ state constraints

自动驾驶之心Solve by OSQP
P1, P2, P3, P4
• l′ continuity constraint
• l continuity constraint

References
1. Antoniou A, Lu W S. Practical optimization: algorithms and engineering applications[M]. New York: Springer, 2007.
2. Numerical optimization[M]. New York, NY: Springer New York, 1999.
3. Practical Optimization: Basic Multidimensional Gradient Methods. László Kozma Lkozma, Helsinki University of
Technology.
4. https://www.brnt.eu/phd/node10.html
5. http://www.cs.cmu.edu/~aarti/Class/10725_Fall17/Lecture_Slides/convex-fns.pdf
6. https://yosinski.com/mlss12/MLSS-2012-Vandenberghe-Convex-Optimization/
7. https://osqp.org/
8. https://coin-or.github.io/Ipopt/
9. https://en.wikipedia.org/wiki/Frenet%E2%80%93Serret_formulas
10. https://blog.csdn.net/u013468614/article/details/108748016
11. Zhang Y, Sun H, Zhou J, et al. Optimal vehicle path planning using quadratic optimization for baidu apollo open
platform[C]//2020 IEEE Intelligent Vehicles Symposium (IV). IEEE, 2020: 978-984.
自动驾驶之心

Thanks

<!-- course-full-migration:autodrive:规划控制理论-实战课程-ea2c4d09 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20230718-规划控制理论&实战课程-ok · 2.1 -基于搜索的规划算法

Search-based Path Planning Methods
自动驾驶之心

• Path Finding Problem Overview
• Graph Basic
• Graph Search Methods
• Breadth First Search (BFS)
• Dijkstra Algorithm
• A* Algorithm
• Dynamic Programming
Outline
自动驾驶之心

Path Finding Problem
• We want to find the optimial path from start point to
the end point.
• What is optimal ?
• distance, travel time, energy...
• To find this path we can use a graph search algorithm,
which works when the map is represented as a graph.
自动驾驶之心

Input:
• Graph: A graph is a set of locations (“nodes”) and the
connections (“edges”) between them.
• Start and end location
Output:
• The path composed of nodes and edges
topological map grid map
Path Finding Problem
自动驾驶之心

Graph Basic
A
B
C
E
D
Undirected Graph
A
B
C
E
D
Directed Graph
A
B
C
E
D
5
3
2 6
5
1
4
Weighted Graph
自动驾驶之心

Some ways to Construct Graph
2d grid map probabilistic roadmap
state graph sampled from control space state graph sampled from state space
自动驾驶之心

• Breadth First Search (BFS)
• Dijkstra Algorithm
• A* Algorithm
Graph Search Methods
自动驾驶之心

Graph Traversal Algorithm
Path:  0 -> 1 -> 2 -> 3 -> 4 -> 5 -> 6 Path:  0 -> 1 -> 3 -> 4 -> 2 -> 5 -> 6
自动驾驶之心

BFS or DFS ?
https://huakunshen.github.io/GraphSearchVisualizer/
BFS path DFS path
自动驾驶之心

Dive into BFS
Algorithm BFS (G, start) :
• let Q be queue
• Q.enqueue(start)
• mark start as visited
• while (Q is not empty) :
• v := Q.dequeue()
• if v is the goal :
• return v
• for all neighbours n of v in Graph G :
• if n is not visited:
• Q.enqueue(n)
• n.parent := v
• mark n as visited
• Input: A graph G and a starting node
• Output: Goal state. The parent links trace the shortest path back to rootIt uses a queue (First In First Out)
自动驾驶之心

BFS Search Process
A
B
C
F
E
D
Visited
Queue
A
B
C
F
E
D
FRONT
A
AVisited
Queue
FRONT
Parent(A) = Null
自动驾驶之心

BFS Search Process
A
B
C
F
E
D B C
A B CVisited
Queue
FRONT
A
B
C
F
E
D C D
A B C DVisited
Queue
FRONT
Parent(B) = A
Parent(C) = A
Parent(C) = A
Parent(B) = A
Parent(D) = B
Parent(A) = Null
Parent(A) = Null
自动驾驶之心

BFS Search Process
A
B
C
F
E
D D
A B C DVisited
Queue
FRONT
A
B
C
F
E
D E F
A B C D E FVisited
Queue
FRONT
Parent(C) = A
Parent(B) = A
Parent(D) = B
Parent(E) = D
Parent(F) = D
Parent(A) = Null
Parent(A) = Null
Parent(B) = A
Parent(C) = A
Parent(D) = B
自动驾驶之心

BFS Search Process
A B C D E FVisited
Queue
FRONT
F
A B C D E FVisited
Queue
FRONT
A
B
C
F
E
D
Parent(C) = A
Parent(B) = A
Parent(D) = B
Parent(E) = D
Parent(F) = D
Parent(A) = Null
A
B
C
F
E
D
Parent(C) = A
Parent(B) = A
Parent(D) = B
Parent(E) = D
Parent(F) = D
Parent(A) = Null
自动驾驶之心

• Breadth First Search (BFS)
• BFS explores equally in all directions.
• If the weight of each edge is 1, the path searched by BFS is the optimal
solution.
• In some path finding scenarios there are different costs for different types
of movement. How to get optimal path in the weighted graph?
Summary
自动驾驶之心

• Breadth First Search (BFS)
• Dijkstra Algorithm
• A* Algorithm
Graph Search Methods
自动驾驶之心

Dijkstra
• Core ideas
• Compared to BFS, Dijkstra maintain a new variable g(n), g (n) represents
the cumulative cost from the starting node to the current node “n”.
• Visit the node with lowest accumulated cost g from openset, instead of
visiting the first node from queue.
自动驾驶之心

Dijkstra
• Priority queue
• Each element in a priority queue has an associated priority. In a priority queue,
elements with high priority are served before elements with low priority.
自动驾驶之心

Algorithm Dijkstra (G, start) :
• let open_list be priority queue
• open_list .push(start, 0)
• g[start] := 0
• while (open_list is not empty) :
• current := open_list.pop()
• mark current as visited
• if current is the goal :
• return current
• for all unvisited neighbours next of current in Graph G :
• next_cost := g[current] + cost(current, next)
• if next is not in open_list:
• open_list.push(next, next_cost)
• else:
• if g[next] > next_cost:
• g[next] := next_cost
• Input: A graph G and a starting node
• Output: Goal state. The parent links trace the shortest path back to root
Dijkstra
自动驾驶之心

Dijkstra Search Process
自动驾驶之心

Dijkstra Search Process
自动驾驶之心

Dijkstra Search Process
自动驾驶之心

Dijkstra Search Process
自动驾驶之心

Dijkstra Search Process
自动驾驶之心

Dijkstra Search Process
• E is the target node, so the search is complete
• backtrack from the target node to obtain the complete path
• E -> D -> B -> A
• the shortest path from A to E is A -> B -> D -> E,  and the total cost is 11
自动驾驶之心

Summary
• Pros
• Dijkstra algorithm can find the shortest paths from a start node to all
other nodes on the graph.
• Dijkstra algorithm satisfies the principle of optimality.
• Cons
• The algorithm's directive is to always follow the shortest path from its
open list, regardless of the direction or proximity to the target. so when
using it to search for the shortest path to one specific target, it can be
inefficient.
自动驾驶之心

• Breadth First Search (BFS)
• Dijkstra Algorithm
• A* Algorithm
Graph Search Methods
自动驾驶之心

• Core ideas
• Dijkstra algorithm doesn't know where the goal is, it only searches in
each direction. A* estimates the cost to the goal point as heuristic
information to improve efficiency.
• Heuristic function h(n) represents the estimated cost from node “n” to the
goal.
• Using f-score to evaluate the cost of each node: f(n) = g(n) + h(n).
• Select the node with lowest f-score from openlist, rather than the g-score
in Dijkstra algorithm.
A*
自动驾驶之心

Algorithm Astar (G, start) :
• let open_list be priority queue
• g[start] := 0
• f[start] := g[start] + h[start]
• open_list.push(start, f[start])
• while (open_list is not empty) :
• current := open_list.pop()
• mark current as visited
• if current is the goal :
• return current
• for all unvisited neighbours next of current in Graph G :
• next_cost := g[current] + cost(current, next)
• if next is not in open_list:
• open_list.push(next, next_cost + h[next])
• else:
• if g[next] > next_cost:
• g[next] := next_cost
• f[next] := next_cost + h[next]
• Input: A graph G and a starting node
• Output: Goal state. The parent links trace the shortest path back to root
A*
自动驾驶之心

A* Search Process
Graph annotated with heuristic values
The heuristic function used here is a black box
• In this example, we will consider a small graph and use the A*
algorithm to find the shortest path from A to F.
自动驾驶之心

A* Search Process
自动驾驶之心

A* Search Process
自动驾驶之心

A* Search Process
自动驾驶之心

A* Search Process
自动驾驶之心

A* Search Process
• F is the target node so the search is complete
• backtrack from the target node to obtain the complete path
• F -> D -> A
• the shortest path from A to F is A -> D -> F
自动驾驶之心

Heuristic Function Design
• There is no single best heuristic to use in path finding, as every
application is different.
• For example, if the cost relates to a distance, it could be estimated
by calculating the "straight line" distance between the nodes.
• Euclidian distance
• Manhattan distance
• Great circle distance
自动驾驶之心

Heuristic Function Design
• Euclidian distance
• Manhattan distance
• Great circle distance
Let p have cartesian coordinates(p1, p2), and let point q have coordinates(q1, q2)
自动驾驶之心

Optimality
• It is very important that the heuristic function does not overestimate costs.
• As long as the heuristic function provides an estimate that is less than the
actual cost, A* will always find an optimal path and will generally find it much
faster than Dijkstra’s algorithm.
自动驾驶之心

What’s Wrong with Overestimated Heuristics?
A
B
C
D
g = 0
h = 8
g = 3
h = 7
g = 9
h = 0
g = 4
h = 5
3 6
4 6
• The heuristic function of node B overestimates its cost to the goal.
• This overestimation leads the search algorithm to believe that the overall cost of node C
is lower than that of node B, making node C to be visited before node B, resulting in the
final result not being the optimal path.
自动驾驶之心

Heuristic Function Design in Gridmap
8-connected
4-connected
• When using 8-connected graph, Manhattan
distance heuristic overestimate costs!
• Euclidian distance is always admissible.
自动驾驶之心

Efficiency and Accuracy
Dijkstra
A* with euclidian distance heuristic
• h(n) = 0 :
• A* will degenerate into Dijkstra algorithm.
• h(n) < cost(n, goal) :
• A* satisfy optimality, faster than Dijkstra algorithm.
• h(n) = cost(n, goal) :
• A* satisfy optimality, and achieving the highest efficiency.
• h(n) > cost(n, goal),
• The heuristic function overestimates the actual cost, and
A* does not satisfy optimality.
自动驾驶之心

Efficiency and Accuracy
Dijkstra A* with euclidian distance heuristic
http://qiao.github.io/PathFinding.js/visual/
自动驾驶之心

• Breadth First Search (BFS)
• BFS explores equally in all directions.
• If the weight of each edge is 1, the path searched by BFS is the optimal solution.
• Dijkstra Algorithm
• Compared to BFS, Dijkstra favors lower cost paths, Instead of exploring all possible paths
equally, and it satisfies optimality in weighted graph.
• If the weight of the edges in the graph is 1, Dijkstra and BFS are equivalent.
• A* Algorithm
• A* is a modification of Dijkstra’s Algorithm, which adds heuristic function to improve search
efficiency.
• The design of heuristic function will impact efficiency and accuracy.
Summary
自动驾驶之心

自动驾驶之心
Dynamic Programming

自动驾驶之心
• Dynamic programming is a computer programming technique where an algorithmic
problem is first broken down into sub-problems, the results are saved, and then the
sub-problems are optimized to find the overall solution.
• Signs of dynamic programming suitability
• Optimal substructure
• We can break a larger problem into similar subproblems. If we can solve
the subproblems optimally we can use them to solve the main problem.
• Overlapping subproblems
• The recursive solution to the problem contains subproblems that are
repeated multiple times.
What is Dynamic Programming

自动驾驶之心
Tiny Example of Dynamic Programming
• Fibonacci number series
• 0, 1, 1, 2, 3, 5, 8, 13, 21, 34 . . .
The recursive formula for Fibonacci sequence

自动驾驶之心
Tiny Example of Dynamic Programming

自动驾驶之心
Dynamic Programming in Path Search
S
A
B
C
D
E
F
G
1
2
5
4
5
11
9
16
2
18
13
2
Cost S, G = min
1 + Cost(A, G)
2 + Cost(B, G)
5 + Cost(C, G)
Cost A, G = min 4 + Cost(D, G) 11 + Cost(E, G) Cost D, G = 18 Cost E, G = 13
Cost B, G = min
9 + Cost(D, G)
5 + Cost(E, G)
16 + Cost(F, G)
Cost C, G = ⋯
Cost D, G = ⋯
...

自动驾驶之心
Dynamic Programming in Path Search
S
A
B
C
D
E
F
G
1
2
5
4
5
11
9
16
2
18
13
2
1. g(S) = 0
2. g(A) = g(S) + 1 = 1
3. g(B) = g(S) + 2 = 2
4. g(C) = g(S) + 5 = 5
5. g(D) = min(g(A) + 4, g(B) + 9) = 5
6. g(E) = min(g(A) + 11, g(B) + 5) = 7
7. g(F) = min(g(B) + 16, g(C) + 2) = 7
8. g(G) = min(g(D) + 18, g(E) + 13, g(F) + 2) = 9
• Forward Method

自动驾驶之心
Dynamic Programming in Path Search
S
A
B
C
D
E
F
G
1
2
5
4
5
11
9
16
2
18
13
2
1. f(D) = 18
2. f(E) = 13
3. f(F) = 2
4. f(A) = min(4 + f(D), 11 + f(E)) = 22
5. f(B) = min(9 + f(D), 5 + f(E), 16 + f(F)) = 18
6. f(C) = 2 + f(F) = 5
7. f(S) = min(1 + f(A), 2 + f(B), 5 + f(C)) = 9
• Backward Method

References
1. https://huakunshen.github.io/GraphSearchVisualizer/
2. https://www.redblobgames.com/pathfinding/a-star/introduction.html
3. https://en.wikipedia.org/wiki/Queue_(abstract_data_type)
4. https://www.baeldung.com/cs/priority-queue
5. https://en.wikipedia.org/wiki/Great-circle_distance
6. http://qiao.github.io/PathFinding.js/visual/
7. https://www.spiceworks.com/tech/devops/articles/what-is-dynamic-
programming/
自动驾驶之心

Thanks
自动驾驶之心

<!-- course-full-migration:autodrive:深蓝学院-规划控制实战-6924ad41 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 深蓝学院-规划控制实战-ok · L8 mission planning

�������������������
��������������������
�������

��������������� �������������������������
���������

Route Planning/Mission Planning
� ������������� �������
� ����������������������������
Common method
� �������������������������
� �������������������
Cost arrangement
Outline

Mission Planning
Functionality of mission planning:  ������������������������������������������������������
���������������������������������������������������
� ��������������������������������������������������
Start position
Goal (target)
Lane graph
Route planning Route (sequence of lanes/road segments)
Cost function

Mission Planning
���������������������������������������������������������� ��������������������������
����������������������
� ������������������������������������������������������������������������������� �������������
� ������������������������������������������������������������������������������������
� �������������������������������������������������������������������������

Dijkstra Algorithm

Mission Planning: Dijkstra
Problem��
����������������������������������������������������������nn ������������mm ������������������������������������
���������������������������������������������������������������������������������������������������������������
����������������������������� ����������������������������������������������������������������
���������������������������single-source shortest paths problem�
Basics of Dijkstra's Algorithm
� �����������������������������������������������������������������������������������������������������������������
������������������������������������������������������������������������������
� ������������������������������������������������������������������������������������������������������������
������������������������������������������������
� �������������������������������������������������������������������������������������������������������������
�����������������������������������
� ������������������������������������������������������������������������������������������������������������������
����������������������������������������������������������������������������������������������������
SSSS

Mission Planning: Dijkstra
���������������������dd[ ] ��������������������� vv �������������������������������������������������
���� ss ��vv ��dd[vv]. ���������dd[ss] = 0�����������������������������������������������������������������
������������������������������������������������������������������������������������������������
�����������������������������������
dd[vv] = ∞, vv ≠ ss
����������������������������������������uu[ ] ����������������������������vv ���������������������
������������������������������������
uu[vv] = ffffffssff
���������������������������������nn ��������������������������������������vv ����������������������
��������������������������������dd vv .
�����������������������������������������������������ss �����������������

Mission Planning: Dijkstra
�������������������vv ����������������������������vv relaxations ��������������������������������
���� (vv, tttt) �����������������������������������������������������������������������������dd[tttt]. ���
�������������������������������������ffffnn�����������������������������
dd[tttt] = min(dd[tttt], dd[vv] + ffffnn)
�������������������������������������������������������������������������������� �������������������������
����������������������������������������������������������������������������dd[vv] ����������������
����������������������� ���������������vv.
�������������������������������������������������������������������ss������������dd[vv] ��������������
��������������������������������������������������������������������������������������������������������
���������������������������������������������������������������������������������������������������
�����������������������������������

� ��������������������������������������������������
� ���������������������������������������������������
� �������
� Visit the unvisited vertex with the smallest known
distance from the start vertex
� For the current vertex, examine its unvisited neighbours
� For the current vertex, calculate distance of each
neighbour from start vertex
� If the calculated distance of a vertex is less that the
known distance, update the shortest distance
� Update the previous vertex for each of the updated
distances
� Add the current vertex to the list of visited vertices
� ��������������������������
Dijkstra’s Shortest Path Algorithm
Vertex
Shortest
Distance from
A
Previous
Vertex
A
B
C
D
E
A B
D E
C
6
1
1
2 2
5
5

� Let distance of start vertex from start vertex = 0
� Let distance of all other vertices from start = inf
� �������
� Visit the unvisited vertex with the smallest known
distance from the start vertex
� For the current vertex, examine its unvisited neighbours
� For the current vertex, calculate distance of each
neighbour from start vertex
� If the calculated distance of a vertex is less that the
known distance, update the shortest distance
� Update the previous vertex for each of the updated
distances
� Add the current vertex to the list of visited vertices
� ��������������������������
Dijkstra’s Shortest Path Algorithm
Vertex
Shortest
Distance from
A
Previous
Vertex
A 0
B ∞
C ∞
D ∞
E ∞
A B
D E
C
6
1
1
2 2
5
5
������������������������������������

� ��������������������������������������������������
� ���������������������������������������������������
� �������
� Visit the unvisited vertex with the smallest known
distance from the start vertex
� For the current vertex, examine its unvisited neighbours
� For the current vertex, calculate distance of each
neighbour from start vertex
� If the calculated distance of a vertex is less that the
known distance, update the shortest distance
� Update the previous vertex for each of the updated
distances
� Add the current vertex to the list of visited vertices
� ��������������������������
Dijkstra’s Shortest Path Algorithm
Vertex
Shortest
Distance from
A
Previous
Vertex
A 0
B ∞
C ∞
D ∞
E ∞
A B
D E
C
6
1
1
2 2
5
5
������������������������������������

� ��������������������������������������������������
� ���������������������������������������������������
� �������
� Visit the unvisited vertex with the smallest known
distance from the start vertex
� For the current vertex, examine its unvisited neighbours
� For the current vertex, calculate distance of each
neighbour from start vertex
� If the calculated distance of a vertex is less that the
known distance, update the shortest distance
� Update the previous vertex for each of the updated
distances
� Add the current vertex to the list of visited vertices
� ��������������������������
Dijkstra’s Shortest Path Algorithm
Vertex
Shortest
Distance from
A
Previous
Vertex
A 0
B ∞
C ∞
D ∞
E ∞
A B
D E
C
6
1
1
2 2
5
5
������������������������������������

� ��������������������������������������������������
� ���������������������������������������������������
� �������
� Visit the unvisited vertex with the smallest known
distance from the start vertex
� For the current vertex, examine its unvisited neighbours
� For the current vertex, calculate distance of each
neighbour from start vertex
� If the calculated distance of a vertex is less that the
known distance, update the shortest distance
� Update the previous vertex for each of the updated
distances
� Add the current vertex to the list of visited vertices
� ��������������������������
Dijkstra’s Shortest Path Algorithm
Vertex
Shortest
Distance from
A
Previous
Vertex
A 0
B ∞
C ∞
D ∞
E ∞
A B
D E
C
6
1
1
2 2
5
5
������������������������������������
�����
�����

� ��������������������������������������������������
� ���������������������������������������������������
� �������
� Visit the unvisited vertex with the smallest known
distance from the start vertex
� For the current vertex, examine its unvisited neighbours
� For the current vertex, calculate distance of each
neighbour from start vertex
� If the calculated distance of a vertex is less that the
known distance, update the shortest distance
� Update the previous vertex for each of the updated
distances
� Add the current vertex to the list of visited vertices
� ��������������������������
Dijkstra’s Shortest Path Algorithm
Vertex
Shortest
Distance from
A
Previous
Vertex
A 0
B ∞
C ∞
D ∞
E ∞
A B
D E
C
6
1
1
2 2
5
5
������������������������������������
�����
�����

� ��������������������������������������������������
� ���������������������������������������������������
� �������
� Visit the unvisited vertex with the smallest known
distance from the start vertex
� For the current vertex, examine its unvisited neighbours
� For the current vertex, calculate distance of each
neighbour from start vertex
� If the calculated distance of a vertex is less that the
known distance, update the shortest distance
� Update the previous vertex for each of the updated
distances
� Add the current vertex to the list of visited vertices
� ��������������������������
Dijkstra’s Shortest Path Algorithm
Vertex
Shortest
Distance from
A
Previous
Vertex
A 0
B 6
C ∞
D 1
E ∞
A B
D E
C
6
1
1
2 2
5
5
������������������������������������
�����
�����

� ��������������������������������������������������
� ���������������������������������������������������
� �������
� Visit the unvisited vertex with the smallest known
distance from the start vertex
� For the current vertex, examine its unvisited neighbours
� For the current vertex, calculate distance of each
neighbour from start vertex
� If the calculated distance of a vertex is less that the
known distance, update the shortest distance
� Update the previous vertex for each of the updated
distances
� Add the current vertex to the list of visited vertices
� ��������������������������
Dijkstra’s Shortest Path Algorithm
Vertex
Shortest
Distance from
A
Previous
Vertex
A 0
B 6 A
C ∞
D 1 A
E ∞
A B
D E
C
6
1
1
2 2
5
5
������������������������������������
�����
�����

� ��������������������������������������������������
� ���������������������������������������������������
� �������
� Visit the unvisited vertex with the smallest known
distance from the start vertex
� For the current vertex, examine its unvisited neighbours
� For the current vertex, calculate distance of each
neighbour from start vertex
� If the calculated distance of a vertex is less that the
known distance, update the shortest distance
� Update the previous vertex for each of the updated
distances
� Add the current vertex to the list of visited vertices
� ��������������������������
Dijkstra’s Shortest Path Algorithm
Vertex
Shortest
Distance from
A
Previous
Vertex
A 0
B 6 A
C ∞
D 1 A
E ∞
A B
D E
C
6
1
1
2 2
5
5
����������������������������������

� ��������������������������������������������������
� ���������������������������������������������������
� �������
� Visit the unvisited vertex with the smallest known
distance from the start vertex
� For the current vertex, examine its unvisited neighbours
� For the current vertex, calculate distance of each
neighbour from start vertex
� If the calculated distance of a vertex is less that the
known distance, update the shortest distance
� Update the previous vertex for each of the updated
distances
� Add the current vertex to the list of visited vertices
� ��������������������������
Dijkstra’s Shortest Path Algorithm
Vertex
Shortest
Distance from
A
Previous
Vertex
A 0
B 6 A
C ∞
D 1 A
E ∞
A B
D E
C
6
1
1
2 2
5
5
����������������������������������

� ��������������������������������������������������
� ���������������������������������������������������
� �������
� Visit the unvisited vertex with the smallest known
distance from the start vertex
� For the current vertex, examine its unvisited neighbours
� For the current vertex, calculate distance of each
neighbour from start vertex
� If the calculated distance of a vertex is less that the
known distance, update the shortest distance
� Update the previous vertex for each of the updated
distances
� Add the current vertex to the list of visited vertices
� ��������������������������
Dijkstra’s Shortest Path Algorithm
A B
D E
C
6
1
1
2 2
5
5
Vertex
Shortest
Distance from
A
Previous
Vertex
A 0
B 6 A
C ∞
D 1 A
E ∞����������������������������������

� ��������������������������������������������������
� ���������������������������������������������������
� �������
� Visit the unvisited vertex with the smallest known
distance from the start vertex
� For the current vertex, examine its unvisited neighbours
� For the current vertex, calculate distance of each
neighbour from start vertex
� If the calculated distance of a vertex is less that the
known distance, update the shortest distance
� Update the previous vertex for each of the updated
distances
� Add the current vertex to the list of visited vertices
� ��������������������������
Dijkstra’s Shortest Path Algorithm
A B
D E
C
6
1
1
2 2
5
5
Vertex
Shortest
Distance from
A
Previous
Vertex
A 0
B 6 A
C ∞
D 1 A
E ∞����������������������������������
�����
�����

� ��������������������������������������������������
� ���������������������������������������������������
� �������
� Visit the unvisited vertex with the smallest known
distance from the start vertex
� For the current vertex, examine its unvisited neighbours
� For the current vertex, calculate distance of each
neighbour from start vertex
� If the calculated distance of a vertex is less that the
known distance, update the shortest distance
� Update the previous vertex for each of the updated
distances
� Add the current vertex to the list of visited vertices
� ��������������������������
Dijkstra’s Shortest Path Algorithm
����������������������������������
A B
D E
C
6
1
1
2 2
5
5
Vertex
Shortest
Distance from
A
Previous
Vertex
A 0
B 6 A
C ∞
D 1 A
E ∞
�����
�����

� ��������������������������������������������������
� ���������������������������������������������������
� �������
� Visit the unvisited vertex with the smallest known
distance from the start vertex
� For the current vertex, examine its unvisited neighbours
� For the current vertex, calculate distance of each
neighbour from start vertex
� If the calculated distance of a vertex is less that the
known distance, update the shortest distance
� Update the previous vertex for each of the updated
distances
� Add the current vertex to the list of visited vertices
� ��������������������������
Dijkstra’s Shortest Path Algorithm
����������������������������������
A B
D E
C
6
1
1
2 2
5
5
Vertex
Shortest
Distance from
A
Previous
Vertex
A 0
B 3 A
C ∞
D 1 A
E 2
�����
�����

� ��������������������������������������������������
� ���������������������������������������������������
� �������
� Visit the unvisited vertex with the smallest known
distance from the start vertex
� For the current vertex, examine its unvisited neighbours
� For the current vertex, calculate distance of each
neighbour from start vertex
� If the calculated distance of a vertex is less that the
known distance, update the shortest distance
� Update the previous vertex for each of the updated
distances
� Add the current vertex to the list of visited vertices
� ��������������������������
Dijkstra’s Shortest Path Algorithm
����������������������������������
A B
D E
C
6
1
1
2 2
5
5
Vertex
Shortest
Distance from
A
Previous
Vertex
A 0
B 3 D
C ∞
D 1 A
E 2 D

� ��������������������������������������������������
� ���������������������������������������������������
� �������
� Visit the unvisited vertex with the smallest known
distance from the start vertex
� For the current vertex, examine its unvisited neighbours
� For the current vertex, calculate distance of each
neighbour from start vertex
� If the calculated distance of a vertex is less that the
known distance, update the shortest distance
� Update the previous vertex for each of the updated
distances
� Add the current vertex to the list of visited vertices
� ��������������������������
Dijkstra’s Shortest Path Algorithm
Vertex
Shortest
Distance from
A
Previous
Vertex
A 0
B 3 D
C ∞
D 1 A
E 2 D
A B
D E
C
6
1
1
2 2
5
5
������������� ����������������������

� ��������������������������������������������������
� ���������������������������������������������������
� �������
� Visit the unvisited vertex with the smallest known
distance from the start vertex
� For the current vertex, examine its unvisited neighbours
� For the current vertex, calculate distance of each
neighbour from start vertex
� If the calculated distance of a vertex is less that the
known distance, update the shortest distance
� Update the previous vertex for each of the updated
distances
� Add the current vertex to the list of visited vertices
� ��������������������������
Dijkstra’s Shortest Path Algorithm
Vertex
Shortest
Distance from
A
Previous
Vertex
A 0
B 3 D
C ∞
D 1 A
E 2 D
A B
D E
C
6
1
1
2 2
5
5
�����������������������������������

� ��������������������������������������������������
� ���������������������������������������������������
� �������
� Visit the unvisited vertex with the smallest known
distance from the start vertex
� For the current vertex, examine its unvisited neighbours
� For the current vertex, calculate distance of each
neighbour from start vertex
� If the calculated distance of a vertex is less that the
known distance, update the shortest distance
� Update the previous vertex for each of the updated
distances
� Add the current vertex to the list of visited vertices
� ��������������������������
Dijkstra’s Shortest Path Algorithm
Vertex
Shortest
Distance from
A
Previous
Vertex
A 0
B 3 D
C ∞
D 1 A
E 2 D
A B
D E
C
6
1
1
2 2
5
5
�����������������������������������

� ��������������������������������������������������
� ���������������������������������������������������
� �������
� Visit the unvisited vertex with the smallest known
distance from the start vertex
� For the current vertex, examine its unvisited neighbours
� For the current vertex, calculate distance of each
neighbour from start vertex
� If the calculated distance of a vertex is less that the
known distance, update the shortest distance
� Update the previous vertex for each of the updated
distances
� Add the current vertex to the list of visited vertices
� ��������������������������
Dijkstra’s Shortest Path Algorithm
Vertex
Shortest
Distance from
A
Previous
Vertex
A 0
B 3 D
C ∞
D 1 A
E 2 D
A B
D E
C
6
1
1
2 2
5
5
�����������������������������������
�����
�����

� ��������������������������������������������������
� ���������������������������������������������������
� �������
� Visit the unvisited vertex with the smallest known
distance from the start vertex
� For the current vertex, examine its unvisited neighbours
� For the current vertex, calculate distance of each
neighbour from start vertex
� If the calculated distance of a vertex is less that the
known distance, update the shortest distance
� Update the previous vertex for each of the updated
distances
� Add the current vertex to the list of visited vertices
� ��������������������������
Dijkstra’s Shortest Path Algorithm
Vertex
Shortest
Distance from
A
Previous
Vertex
A 0
B 3 D
C ∞
D 1 A
E 2 D
A B
D E
C
6
1
1
2 2
5
5
�����������������������������������
�����
�����

� ��������������������������������������������������
� ���������������������������������������������������
� �������
� Visit the unvisited vertex with the smallest known
distance from the start vertex
� For the current vertex, examine its unvisited neighbours
� For the current vertex, calculate distance of each
neighbour from start vertex
� If the calculated distance of a vertex is less that the
known distance, update the shortest distance
� Update the previous vertex for each of the updated
distances
� Add the current vertex to the list of visited vertices
� ��������������������������
Dijkstra’s Shortest Path Algorithm
Vertex
Shortest
Distance from
A
Previous
Vertex
A 0
B 3 D
C 7
D 1 A
E 2 D
A B
D E
C
6
1
1
2 2
5
5
�����������������������������������
�����
�����

� ��������������������������������������������������
� ���������������������������������������������������
� �������
� Visit the unvisited vertex with the smallest known
distance from the start vertex
� For the current vertex, examine its unvisited neighbours
� For the current vertex, calculate distance of each
neighbour from start vertex
� If the calculated distance of a vertex is less that the
known distance, update the shortest distance
� Update the previous vertex for each of the updated
distances
� Add the current vertex to the list of visited vertices
� ��������������������������
Dijkstra’s Shortest Path Algorithm
Vertex
Shortest
Distance from
A
Previous
Vertex
A 0
B 3 D
C 7 E
D 1 A
E 2 D
A B
D E
C
6
1
1
2 2
5
5
�����������������������������������
�����
�����

� ��������������������������������������������������
� ���������������������������������������������������
� �������
� Visit the unvisited vertex with the smallest known
distance from the start vertex
� For the current vertex, examine its unvisited neighbours
� For the current vertex, calculate distance of each
neighbour from start vertex
� If the calculated distance of a vertex is less that the
known distance, update the shortest distance
� Update the previous vertex for each of the updated
distances
� Add the current vertex to the list of visited vertices
� ��������������������������
Dijkstra’s Shortest Path Algorithm
A B
D E
C
6
1
1
2 2
5
5
������������������������������������
Vertex
Shortest
Distance from
A
Previous
Vertex
A 0
B 3 D
C 7 E
D 1 A
E 2 D

� ��������������������������������������������������
� ���������������������������������������������������
� �������
� Visit the unvisited vertex with the smallest known
distance from the start vertex
� For the current vertex, examine its unvisited neighbours
� For the current vertex, calculate distance of each
neighbour from start vertex
� If the calculated distance of a vertex is less that the
known distance, update the shortest distance
� Update the previous vertex for each of the updated
distances
� Add the current vertex to the list of visited vertices
� ��������������������������
Dijkstra’s Shortest Path Algorithm
Vertex
Shortest
Distance from
A
Previous
Vertex
A 0
B 3 D
C 7 E
D 1 A
E 2 D
A B
D E
C
6
1
1
2 2
5
5
������������������������������������

� ��������������������������������������������������
� ���������������������������������������������������
� �������
� Visit the unvisited vertex with the smallest known
distance from the start vertex
� For the current vertex, examine its unvisited neighbours
� For the current vertex, calculate distance of each
neighbour from start vertex
� If the calculated distance of a vertex is less that the
known distance, update the shortest distance
� Update the previous vertex for each of the updated
distances
� Add the current vertex to the list of visited vertices
� ��������������������������
Dijkstra’s Shortest Path Algorithm
Vertex
Shortest
Distance from
A
Previous
Vertex
A 0
B 3 D
C 7 E
D 1 A
E 2 D
A B
D E
C
6
1
1
2 2
5
5
������������������������������������

� ��������������������������������������������������
� ���������������������������������������������������
� �������
� Visit the unvisited vertex with the smallest known
distance from the start vertex
� For the current vertex, examine its unvisited neighbours
� For the current vertex, calculate distance of each
neighbour from start vertex
� If the calculated distance of a vertex is less that the
known distance, update the shortest distance
� Update the previous vertex for each of the updated
distances
� Add the current vertex to the list of visited vertices
� ��������������������������
Dijkstra’s Shortest Path Algorithm
Vertex
Shortest
Distance from
A
Previous
Vertex
A 0
B 3 D
C 7 E
D 1 A
E 2 D
A B
D E
C
6
1
1
2 2
5
5
������������������������������������
�����

� ��������������������������������������������������
� ���������������������������������������������������
� �������
� Visit the unvisited vertex with the smallest known
distance from the start vertex
� For the current vertex, examine its unvisited neighbours
� For the current vertex, calculate distance of each
neighbour from start vertex
� If the calculated distance of a vertex is less that the
known distance, update the shortest distance
� Update the previous vertex for each of the updated
distances
� Add the current vertex to the list of visited vertices
� ��������������������������
Dijkstra’s Shortest Path Algorithm
Vertex
Shortest
Distance from
A
Previous
Vertex
A 0
B 3 D
C 7 E
D 1 A
E 2 D
A B
D E
C
6
1
1
2 2
5
5
������������������������������������
�����

� ��������������������������������������������������
� ���������������������������������������������������
� �������
� Visit the unvisited vertex with the smallest known
distance from the start vertex
� For the current vertex, examine its unvisited neighbours
� For the current vertex, calculate distance of each
neighbour from start vertex
� If the calculated distance of a vertex is less that the
known distance, update the shortest distance
� Update the previous vertex for each of the updated
distances
� Add the current vertex to the list of visited vertices
� ��������������������������
Dijkstra’s Shortest Path Algorithm
Vertex
Shortest
Distance from
A
Previous
Vertex
A 0
B 3 D
C 7 E
D 1 A
E 2 D
A B
D E
C
6
1
1
2 2
5
5
������������������������������������
�����

� ��������������������������������������������������
� ���������������������������������������������������
� �������
� Visit the unvisited vertex with the smallest known
distance from the start vertex
� For the current vertex, examine its unvisited neighbours
� For the current vertex, calculate distance of each
neighbour from start vertex
� If the calculated distance of a vertex is less that the
known distance, update the shortest distance
� Update the previous vertex for each of the updated
distances
� Add the current vertex to the list of visited vertices
� ��������������������������
Dijkstra’s Shortest Path Algorithm
A B
D E
C
6
1
1
2 2
5
5
�������������������������������������
Vertex
Shortest
Distance from
A
Previous
Vertex
A 0
B 3 D
C 7 E
D 1 A
E 2 D

� ��������������������������������������������������
� ���������������������������������������������������
� �������
� Visit the unvisited vertex with the smallest known
distance from the start vertex
� For the current vertex, examine its unvisited neighbours
� For the current vertex, calculate distance of each
neighbour from start vertex
� If the calculated distance of a vertex is less that the
known distance, update the shortest distance
� Update the previous vertex for each of the updated
distances
� Add the current vertex to the list of visited vertices
� ��������������������������
Dijkstra’s Shortest Path Algorithm
A B
D E
C
6
1
1
2 2
5
5
�������������������������������������
Vertex
Shortest
Distance from
A
Previous
Vertex
A 0
B 3 D
C 7 E
D 1 A
E 2 D

� ��������������������������������������������������
� ���������������������������������������������������
� �������
� Visit the unvisited vertex with the smallest known
distance from the start vertex
� For the current vertex, examine its unvisited neighbours
� For the current vertex, calculate distance of each
neighbour from start vertex
� If the calculated distance of a vertex is less that the
known distance, update the shortest distance
� Update the previous vertex for each of the updated
distances
� Add the current vertex to the list of visited vertices
� ��������������������������
Dijkstra’s Shortest Path Algorithm
Vertex
Shortest
Distance from
A
Previous
Vertex
A 0
B 3 D
C 7 E
D 1 A
E 2 D
A B
D E
C
6
1
1
2 2
5
5
�������������������������������������

� ��������������������������������������������������
� ���������������������������������������������������
� �������
� Visit the unvisited vertex with the smallest known
distance from the start vertex
� For the current vertex, examine its unvisited neighbours
� For the current vertex, calculate distance of each
neighbour from start vertex
� If the calculated distance of a vertex is less that the
known distance, update the shortest distance
� Update the previous vertex for each of the updated
distances
� Add the current vertex to the list of visited vertices
� ��������������������������
Dijkstra’s Shortest Path Algorithm
A B
D E
C
6
1
1
2 2
5
5
��������������������� ������������������
Vertex
Shortest
Distance from
A
Previous
Vertex
A 0
B 3 D
C 7 E
D 1 A
E 2 D

Dijkstra’s Shortest Path Algorithm
� Let distance of start vertex from start vertex = 0
� Let distance of all other vertices from start = inf
� Repeat:
� Visit the unvisited vertex with the smallest known
distance from the start vertex
� For the current vertex, examine its unvisited
neighbours
� For the current vertex, calculate distance of each
neighbour from start vertex
� If the calculated distance of a vertex is less that the
known distance, update the shortest distance
� Update the previous vertex for each of the updated
distances
� Add the current vertex to the list of visited vertices
� Until all vertices visited
A B
D E
C
6
1
1
2 2
5
5
��������������������� ������������������
Vertex
Shortest
Distance from
A
Previous
Vertex
A 0
B 3 D
C 7 E
D 1 A
E 2 D

Mission Planning: Dijkstra (��������������)
�����������������������������nn ������������������������������������������������������������ ���������
������������dd[vv], ���������������������������������(vv, tttt) �������������������������������dd[tttt].
����������������������������������������������
� nn ������������������������������������������������������ OO(nn) �����������������
� mm �������������������
������������������������������������������������������������������������������������
��������OO(nn) ���������������������������������������������������OO(1). ���������������������
����������������������������������������
OO(nn2 + mm)
�����������������������������������������������������mm ≈ nn2�������������������������������� mm ���
��������������������������������������������� nn2������������������������������ OO(nnlog nn +
mm) �������������������������������������������������������������������������������������������
�������

AA∗ Algorithm

Mission Planning: ��
Dijkstra Algorithm:
� ����������������������������
A* Algorithm:
� ����������������������������
� ���������
� �����������������������������������������������������������������

Mission Planning: �� �������������

Mission Planning: �� ����������

Mission Planning: A* heuristic function
ff nn = gg nn + h(nn)
� �����
h(nn) ��������������������������
gg nn �������������������������������nn�������������������
���������������������������������������������������
� ������������������h(nn) ���������������gg(nn) ������������������������������������������������������������������������������������
��������������
� ��h(nn) ����������������������������������������������������������� ������������������������������������������������������������
��������� h(nn) �����������������������������������������������
� ��h(nn) �������������������������������������������� ������������������������������������������������������������������������������
�������������������������������������������������������������������������������������������������������������������������������
����������������������������������������������������������������������
� ��h(nn) �������������������������������������������������� �����������������������������������������������������������������������
���������������
� ������������������������h(nn) ������������������������gg(nn)�����������h(nn) ��������������������������������������������������
�������

Mission Planning: A*
�������������������

Mission Planning: A*
������������������

Mission Planning: A*
�������������������

Mission Planning: A* (Example)
� �������������������������������������������
����������������������������������������������������
���������������������

Mission Planning: A* (Example)
� �������������������������������������������
����������������������������������������������������
���������������������
� ����������������������������������������������
������������������������������������������������

Mission Planning: A* (Example)
� �������������������������������������������
����������������������������������������������������
���������������������
� ������������������������������������������������
�������������������������������������������������
��������
� ��������������������������������������������������
�����������
� ����������������������������������������������������
������������������������������

Mission Planning: A* (Example)
A
B
D
C
E
F
G
N
H
I
K
L
M
O
P
J
�
�
��
�
�
�
�
�
�
�
�
�
�
�
�
�
�
�
��
��
�
�
��
�
�
��

Mission Planning: A* (Example)
�����������������
� �����������������������������������������������
��������������
� ��
� ��������������������������������������������������������
� an educated guess
A
B
D
C
E
F
G
N
H
I
K
L
M
O
P
J
�
�
��
�
�
�
�
�
�
�
�
�
�
�
�
�
�
�
��
��
�
�
��
�
�
��

A
B
D
C
E
F
G
N
H
I
K
L
M
O
P
J
�
�
��
�
�
�
�
�
�
�
�
�
�
�
�
�
�
�
��
��
�
�
��
�
�
��
Mission Planning: A* (Example)
A
B
D
C
E
F
G
N
H
I
K
L
M
O
P
J
�
�
��
�
�
�
�
�
�
�
�
�
�
�
�
�
�
�
��
��
�
�
��
�
�
��
�
�����������������
� �����������������������������������������������
��������������
� ��
� ��������������������������������������������������������
� an educated guess
� ������������������������������������������������������
��������������������������������������������������������

A
B
D
C
E
F
G
N
H
I
K
L
M
O
P
J
�
�
��
�
�
�
�
�
�
�
�
�
�
�
�
�
�
�
��
��
�
�
��
�
�
��
12
4
Mission Planning: A* (Example)
�����������������
� �����������������������������������������������
��������������
� ��
� ��������������������������������������������������������
� an educated guess
� ������������������������������������������������������
��������������������������������������������������������
� ������������������
� �����������������
� ������������������

Vertex Distance from A (g) Heuristic Distance (h) f = g + h Previous vertex
� ��
� ��
� ��
� ��
� ��
� ��
� ��
� ��
� ��
� �
� �
� �
� ��
� �
� �
� �
Mission Planning: A* (Example)
A
B
D
C
E
F
G
N
H
I
K
L
M
O
P
J
�
�
��
�
�
�
�
�
�
�
�
�
�
�
�
�
�
�
��
��
�
�
��
�
�
��
12
4

A
B
D
C
E
F
G
N
H
I
K
L
M
O
P
J
�
�
��
�
�
�
�
�
�
�
�
�
�
�
�
�
�
�
��
��
�
�
��
�
�
��
Vertex Distance from A (g) Heuristic Distance (h) f = g + h Previous vertex
� ��
� ��
� ��
� ��
� ��
� ��
� ��
� ��
� ��
� �
� �
� �
� ��
� �
� �
� ������������ �����������
Mission Planning: A* (Example)

A
B
D
C
E
F
G
N
H
I
K
L
M
O
P
J
�
�
��
�
�
�
�
�
�
�
�
�
�
�
�
�
�
�
��
��
�
�
��
�
�
��
�����������
�����������
Vertex Distance from A (g) Heuristic Distance (h) f = g + h Previous vertex
� � �� ��
� ��
� ��
� ��
� ��
� ��
� ��
� ��
� ��
� �
� �
� �
� ��
� �
� �
� �
Mission Planning: A* (Example)

A
B
D
C
E
F
G
N
H
I
K
L
M
O
P
J
�
�
��
�
�
�
�
�
�
�
�
�
�
�
�
�
�
�
��
��
�
�
��
�
�
��
���������������
�����������
Vertex Distance from A (g) Heuristic Distance (h) f = g + h Previous vertex
� � �� ��
� � �� �� �
� � �� �� �
� ��
� ��
� ��
� ��
� ��
� ��
� �
� �
� �
� ��
� �
� �
� �
Mission Planning: A* (Example)

A
B
D
C
E
F
G
N
H
I
K
L
M
O
P
J
�
�
��
�
�
�
�
�
�
�
�
�
�
�
�
�
�
�
��
��
�
�
��
�
�
��
�������������
������������
Vertex Distance from A (g) Heuristic Distance (h) f = g + h Previous vertex
� � �� ��
� � �� �� �
� � �� �� �
� ��
� ��
� ��
� ��
� ��
� ��
� �
� �
� �
� ��
� �
� �
� �
Mission Planning: A* (Example)

A
B
D
C
E
F
G
N
H
I
K
L
M
O
P
J
�
�
��
�
�
�
�
�
�
�
�
�
�
�
�
�
�
�
��
��
�
�
��
�
�
��
�������������
������������
Vertex Distance from A (g) Heuristic Distance (h) f = g + h Previous vertex
� � �� ��
� � �� �� �
� � �� �� �
� ��
� ��
� ��
� ��
� ��
� ��
� �
� �
� �
� ��
� �
� �
� �
Mission Planning: A* (Example)

Mission Planning: � ��
A
B
D
C
E
F
G
N
H
I
K
L
M
O
P
J
�
�
��
�
�
�
�
�
�
�
�
�
�
�
�
�
�
�
��
��
�
�
��
�
�
��
�������������
������������
Vertex Distance from A (g) Heuristic Distance (h) f = g + h Previous vertex
� � �� ��
� � �� �� �
� � �� �� �
� ��
� ��
� ��
� ��
� ��
� ��
� �
� �
� �
� ��
� �
� �
� �

A
B
D
C
E
F
G
N
H
I
K
L
M
O
P
J
�
�
��
�
�
�
�
�
�
�
�
�
�
�
�
�
�
�
��
��
�
�
��
�
�
��
�������������������
������������
Vertex Distance from A (g) Heuristic Distance (h) f = g + h Previous vertex
� � �� ��
� ��� �� ��� �� �� �
� � �� �� �
� �� �� �� �
� �� �� �� �
� ��
� ��
� �� �� �� �
� ��
� �
� �
� �
� ��
� �
� �
� �
Mission Planning: A* (Example)

A
B
D
C
E
F
G
N
H
I
K
L
M
O
P
J
�
�
��
�
�
�
�
�
�
�
�
�
�
�
�
�
�
�
��
��
�
�
��
�
�
��
�����������������
��������������
Vertex Distance from A (g) Heuristic Distance (h) f = g + h Previous vertex
� � �� ��
� � �� �� �
� � �� �� �
� �� �� �� �
� �� �� �� �
� ��
� ��
� �� �� �� �
� ��
� �
� �
� �
� ��
� �
� �
� �
Mission Planning: A* (Example)

A
B
D
C
E
F
G
N
H
I
K
L
M
O
P
J
�
�
��
�
�
�
�
�
�
�
�
�
�
�
�
�
�
�
��
��
�
�
��
�
�
��
�����������������
��������������
Vertex Distance from A (g) Heuristic Distance (h) f = g + h Previous vertex
� � �� ��
� � �� �� �
� � �� �� �
� ��� � �� ��� �� �� �
� �� �� �� �
� ��
� ��
� �� �� �� �
� ��
� �
� �
� �
� ��
� �
� �
� �
Mission Planning: A* (Example)

Vertex Distance from A (g) Heuristic Distance (h) f = g + h Previous vertex
� � �� ��
� � �� �� �
� � �� �� �
� � �� �� �
� �� �� �� �
� ��
� ��
� �� �� �� �
� ��
� �
� �
� �
� ��
� �
� �
� �
A
B
D
C
E
F
G
N
H
I
K
L
M
O
P
J
�
�
��
�
�
�
�
�
�
�
�
�
�
�
�
�
�
�
��
��
�
�
��
�
�
��
���������������
����������������
Mission Planning: A* (Example)

A
B
D
C
E
F
G
N
H
I
K
L
M
O
P
J
�
�
��
�
�
�
�
�
�
�
�
�
�
�
�
�
�
�
��
��
�
�
��
�
�
��
���������������
����������������
Vertex Distance from A (g) Heuristic Distance (h) f = g + h Previous vertex
� � �� ��
� � �� �� �
� � �� �� �
� � �� �� �
� �� �� �� �
� ��
� ��
� �� �� �� �
� ��
� �
� �
� �
� ��
� �
� �
� �
Mission Planning: A* (Example)

A
B
D
C
E
F
G
N
H
I
K
L
M
O
P
J
�
�
��
�
�
�
�
�
�
�
�
�
�
�
�
�
�
�
��
��
�
�
��
�
�
��
�����������������
����������������
Vertex Distance from A (g) Heuristic Distance (h) f = g + h Previous vertex
� � �� ��
� � �� �� �
� � �� �� �
� ���� �� ��� �� �� �
� ��� �� �� ��� �� �� �
� ��
� ��
� �� �� �� �
� �� �� �� �
� �
� �
� �
� ��
� �
� �
� �
Mission Planning: A* (Example)

A
B
D
C
E
F
G
N
H
I
K
L
M
O
P
J
�
�
��
�
�
�
�
�
�
�
�
�
�
�
�
�
�
�
��
��
�
�
��
�
�
��
���������������
������������������
Vertex Distance from A (g) Heuristic Distance (h) f = g + h Previous vertex
� � �� ��
� � �� �� �
� � �� �� �
� � �� �� �
� ��� �� �� �
� ��
� ��
� �� �� �� �
� �� �� �� �
� �
� �
� �
� ��
� �
� �
� �
Mission Planning: A* (Example)

A
B
D
C
E
F
G
N
H
I
K
L
M
O
P
J
�
�
��
�
�
�
�
�
�
�
�
�
�
�
�
�
�
�
��
��
�
�
��
�
�
��
���������������������
������������������
Vertex Distance from A (g) Heuristic Distance (h) f = g + h Previous vertex
� � �� ��
� � �� �� �
� � �� �� �
� � �� �� �
� ��� �� �� �
� ��
� ��
� �� �� �� �
� �� �� �� �
� �
� �� � �� �
� �� � �� �
� �� �� �� �
� �
� �
� �
Mission Planning: A* (Example)

A
B
D
C
E
F
G
N
H
I
K
L
M
O
P
J
�
�
��
�
�
�
�
�
�
�
�
�
�
�
�
�
�
�
��
��
�
�
��
�
�
��
�������������������
��������������������
Vertex Distance from A (g) Heuristic Distance (h) f = g + h Previous vertex
� � �� ��
� � �� �� �
� � �� �� �
� � �� �� �
� ��� �� �� �
� ��
� ��
� �� �� �� �
� �� �� �� �
� �
� �� � �� �
� �� � �� �
� �� �� �� �
� �
� �
� �
Mission Planning: A* (Example)

A
B
D
C
E
F
G
N
H
I
K
L
M
O
P
J
�
�
��
�
�
�
�
�
�
�
�
�
�
�
�
�
�
�
��
��
�
�
��
�
�
��
�������������������
��������������������
Vertex Distance from A (g) Heuristic Distance (h) f = g + h Previous vertex
� � �� ��
� � �� �� �
� � �� �� �
� � �� �� �
� ��� �� �� �
� ��
� ��
� �� �� �� �
� �� �� �� �
� �
� �� � �� �
� �� � �� �
� �� �� �� �
� �
� �
� �
Mission Planning: A* (Example)

A
B
D
C
E
F
G
N
H
I
K
L
M
O
P
J
�
�
��
�
�
�
�
�
�
�
�
�
�
�
�
�
�
�
��
��
�
�
��
�
�
��
���������������������
��������������������
Vertex Distance from A (g) Heuristic Distance (h) f = g + h Previous vertex
� � �� ��
� � �� �� �
� � �� �� �
� � �� �� �
� ��� �� �� �
� ��
� ��
� �� �� �� �
� �� �� �� �
� �� � �� �
� �� � �� �
� �� � �� �
� �� �� �� �
� �
� �
� �
Mission Planning: A* (Example)

A
B
D
C
E
F
G
N
H
I
K
L
M
O
P
J
�
�
��
�
�
�
�
�
�
�
�
�
�
�
�
�
�
�
��
��
�
�
��
�
�
��
�������������������
����������������������
Vertex Distance from A (g) Heuristic Distance (h) f = g + h Previous vertex
� � �� ��
� � �� �� �
� � �� �� �
� � �� �� �
� ��� �� �� �
� ��
� ��
� �� �� �� �
� �� �� �� �
� �� � �� �
� �� � �� �
� �� � �� �
� �� �� �� �
� �
� �
� �
Mission Planning: A* (Example)

A
B
D
C
E
F
G
N
H
I
K
L
M
O
P
J
�
�
��
�
�
�
�
�
�
�
�
�
�
�
�
�
�
�
��
��
�
�
��
�
�
��
�������������������
����������������������
Vertex Distance from A (g) Heuristic Distance (h) f = g + h Previous vertex
� � �� ��
� � �� �� �
� � �� �� �
� � �� �� �
� ��� �� �� �
� ��
� ��
� �� �� �� �
� �� �� �� �
� �� � �� �
� �� � �� �
� �� � �� �
� �� �� �� �
� �
� �
� �
Mission Planning: A* (Example)

A
B
D
C
E
F
G
N
H
I
K
L
M
O
P
J
�
�
��
�
�
�
�
�
�
�
�
�
�
�
�
�
�
�
��
��
�
�
��
�
�
��
�������������������
����������������������
Vertex Distance from A (g) Heuristic Distance (h) f = g + h Previous vertex
� � �� ��
� � �� �� �
� � �� �� �
� � �� �� �
� ��� �� �� �
� ��
� ��
� �� �� �� �
� �� �� �� �
� �� � �� �
� �� � �� �
� �� � �� �
� �� �� �� �
� �
� �
� �
Mission Planning: A* (Example)

A
B
D
C
E
F
G
N
H
I
K
L
M
O
P
J
�
�
��
�
�
�
�
�
�
�
�
�
�
�
�
�
�
�
��
��
�
�
��
�
�
��
�����������������������
����������������������
Vertex Distance from A (g) Heuristic Distance (h) f = g + h Previous vertex
� � �� ��
� � �� �� �
� � �� �� �
� � �� �� �
� ��� �� �� �
� ��
� ��
� �� �� �� �
� �� �� �� �
� �� � �� �
� �� � �� �
� �� � �� �
� �� �� �� �
� �
� �
� �
Mission Planning: A* (Example)

A
B
D
C
E
F
G
N
H
I
K
L
M
O
P
J
�
�
��
�
�
�
�
�
�
�
�
�
�
�
�
�
�
�
��
��
�
�
��
�
�
��
�����������������������
����������������������
Vertex Distance from A (g) Heuristic Distance (h) f = g + h Previous vertex
� � �� ��
� � �� �� �
� � �� �� �
� � �� �� �
� ��� �� �� �
� ��
� ��
� �� �� �� �
� �� �� �� �
� �� � �� �
� �� � �� �
� �� � �� �
� �� �� �� �
� �� � �� �
� �
� �� � �� �
Mission Planning: A* (Example)

A
B
D
C
E
F
G
N
H
I
K
L
M
O
P
J
�
�
��
�
�
�
�
�
�
�
�
�
�
�
�
�
�
�
��
��
�
�
��
�
�
��
�����������������������
����������������������
Vertex Distance from A (g) Heuristic Distance (h) f = g + h Previous vertex
� � �� ��
� � �� �� �
� � �� �� �
� � �� �� �
� ��� �� �� �
� ��
� ��
� �� �� �� �
� �� �� �� �
� �� � �� �
� �� � �� �
� �� � �� �
� �� �� �� �
� �� � �� �
� �
� �� � �� �
Mission Planning: A* (Example)

A
B
D
C
E
F
G
N
H
I
K
L
M
O
P
J
�
�
��
�
�
�
�
�
�
�
�
�
�
�
�
�
�
�
��
��
�
�
��
�
�
��
�����������������������
����������������������
Vertex Distance from A (g) Heuristic Distance (h) f = g + h Previous vertex
� � �� ��
� � �� �� �
� � �� �� �
� � �� �� �
� ��� �� �� �
� ��
� ��
� �� �� �� �
� �� �� �� �
� �� � �� �
� �� � �� �
� �� � �� �
� �� �� �� �
� �
� �
� �� � �� �
Mission Planning: A* (Example)

��������������������������������
�����������������������������
���������������������������������������������������������������
�����������������������������������������������������������
����������������������������������������
�����������������������������������
������������������������������������������������������
���������������������������������������������������������
�����������������������������������������������
����������������������������
�����������������������������������������������������������������������
���������������
������������������������������������
�������
�������
���������������������
����������������������������������
���������������������������������������������������������������������
����������
Mission Planning: A* procedure

� ������������������������������������
� ������������������������������������������������
� ������������������������������������������������
� ����������������������������������������������
� ��������������������������������������������������������
� ������������������������������
� ����������������������������������������������������
� �����������������������������������������������������������
� ������������������������������������������������������������������
� ���������������������������������������������
Mission Planning: A* Summary

Mission Planning in Autonomous Vehicle
- Lane Graph Cost

Mission Planning
Tree:
�����������������������������������������������������������������������������������������������������������������������
�������������������������������������������������������������������������������������������������������������������������������������
����������������������������������������
��� �����������������������������������������������������������������������
1
1
1
1
1
1
1 1
1
1
1
1 1 2
1
1
1 1 1
1
2
1
1
2
End

Mission Planning: Data Structures
Graph:
����������������������������������������������������������������������������������
Graph Search Algorithms:
����������������������������������������������������������������������������������
����������������������������������������������������������������������������
1
1
1
1
1
1
1
1
11
1
2
2 1
1
1 1
1
1 1
1
1 1
1
1
1
2 2
1
1
1
1 2
1 1
1
2
1
2
2
1
1
1
2
Start
Cost
Node Edge
End

Mission Planning
Convert high precision map to Topo map
Locate the start and end point in the topo
map
Global path search based on A*
Global Path

Mission Planning
Convert high precision map to Topo map
Locate the start and end point in the topo
map
Global path search based on A*
Global Path

Mission Planning
Satellite Map
Map example for a roundabout road and resulting topo map.
Topo Map

Mission Planning
Satellite Map Topo Map

Mission Planning
Map example for an urban road (intersection) and resulting map structure.

Mission Planning
Cost of road graph
���������� ����
������������������������������� �
������������������������������ �
����������������� �
���������������� �
�������������������� �
����������� ��

Mission Planning
�����������������
�� Route 2: L1~L3, L6~L9, L12
Route 1: L1, L4, L5, L10~L12
L6
�����������������

Mission Planning
What if we add more consideration of each path?
� The heuristic distance is changed
� Therefore, final path may be different
A
B
D
C
E
F
G
N
H
I
K
L
M
O
P
J
�
�
��
�
�
�
�
�
�
�
�
�
�
�
�
�
�
�
��
��
�
�
��
�
�
��

Mission Planning: �������
���������������������������������
� ���������������
� ��������������
� �������������������������������������������
��������
��������������
������������������
���������������
�����������������
������������� �������������� �������

��������������������

## 推荐学习资源

- [A* 寻路入门](https://www.redblobgames.com/pathfinding/a-star/introduction.html)
- [Modern Robotics 规划章节](https://modernrobotics.northwestern.edu/)
- [OMPL 规划库](https://ompl.kavrakilab.org/)

## 关联技能点

→ `moveit`、`geo-compute`、`mpc`、`ro-control`、`robot-numopt`、`nav-manip`

