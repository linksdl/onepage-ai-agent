+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "机械臂操作与抓取"
skill_id = "manipulation"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-14"
updated_at = "2026-12-14 00:15"
version = 21
description = "机械臂操作与抓取：力封闭/形封闭、抓取采样、深度抓取、灵巧手触觉与接触力学。"
math = false
+++

# 机械臂操作与抓取

> **等级**：进阶 ｜ **子领域**：动作空间与控制 ｜ **技能 ID**：`manipulation`

## 技能概述

机器人操作研究如何让末端执行器稳定改变物体状态：抓取、放置、插入、开门、装配和工具使用。核心问题是**接触**：手指/夹爪与物体之间如何产生足够约束，既不滑落也不压坏。抓取可从几何稳定性分析，也可用深度网络直接预测可行位姿；真实系统还必须处理触觉、摩擦、遮挡和误差。

主线是：**几何建模 → 抓取生成 → 稳定性分析 → 接触控制 → 触觉反馈 → 失败恢复**。

```mermaid
flowchart TD
    S[物体点云/模型] --> G[抓取候选生成]
    G --> E[稳定性/可达性/碰撞评估]
    E --> P[选择抓取位姿]
    P --> C[接近-接触-闭合-提升]
    C --> T[触觉/力反馈]
    T --> R{稳定?}
    R -->|否| A[调整夹力/重抓/换姿态]
    R -->|是| D[搬运与放置]
```

## 抓取稳定性

| 概念 | 含义 | 直觉 |
| --- | --- | --- |
| 力封闭 | 接触力能抵抗任意外部扰动力/力矩 | 最稳定但条件严格 |
| 形封闭 | 几何形状本身限制物体运动 | 对形状敏感 |
| 摩擦锥 | 接触点允许切向力范围 | 摩擦不足会滑落 |
| 支撑面 | 稳定提升所需接触分布 | 质心投影要落在支撑区 |
| 可操作性 | 抓取后能否完成后续任务 | 不只看“抓得住” |

两点夹持、多点夹持、吸盘、磁吸和嵌套抓取适用条件不同。吸盘依赖表面平整与气密；平行夹爪依赖法向力与摩擦；多指手可包络复杂形状。

## 抓取生成方法

1. **解析/几何方法**：基于物体模型、法线、对跖点和力封闭计算候选；
2. **采样方法**：在物体表面采样候选抓取并用评分函数筛选；
3. **数据驱动方法**：PointNet/GCN/扩散模型预测抓取位姿与成功率，如 AnyGrasp 类；
4. **模仿学习**：从人类示范中学习“在哪里抓、怎么抓”（见 `il`、`human-video-pretrain`）；
5. **闭环抓取**：先粗抓再依据触觉/视觉滑动调整，不假设一次成功。

## 接触控制

- **位置控制**：适合自由空间运动，接触后可能产生过大内力；
- **力控制**：适合装配、擦拭和精密接触；
- **阻抗/导纳控制**：调节末端对扰动的柔顺响应；
- **混合力位控制**：某些方向控位置，某些方向控力；
- **触觉伺服**：用接触中心、法线、滑移信号微调。

接触阶段通常包括：接近 → 预接触 → 闭合/加载 → 稳定提升 → 运输 → 放置/释放。每阶段都应有成功判据和失败恢复。

## 灵巧手与触觉

- 多指灵巧手自由度多，支持包络、捏取和工具使用；
- 触觉阵列/力矩传感器提供接触位置、压力分布、滑移和纹理线索；
- 视觉遮挡时触觉是关键反馈；
- 高维动作空间使学习困难，常用低维动作原语或Shared autonomy；
- Sim-to-real 需要精确建模接触和传感噪声（见 `domain-rand`、`genesis`）。

## 工程要点

- 先判断任务需要“抓稳”还是“可操作”：杯子要防碎，螺丝刀要姿态正确；
- 抓取评分应包含可达性、碰撞、稳定性、任务后姿态；
- 夹力过小滑落、过大损坏物体，需按材质与接触面积调节；
- 点云质量、法线估计和相机标定会直接影响抓取成功率；
- 失败恢复要显式设计：松开重抓、换视角、换接触点、请求人类帮助；
- 与人协作场景需加入安全限制（见 `hri-safety`）。

## 面试追问链

1. **Q**：力封闭和形封闭区别是什么？
   **A**：力封闭靠接触力组合抵抗任意扰动，理论上更稳；形封闭靠几何约束限制运动，依赖物体与手指形状。实际系统常同时使用两者。

2. **Q**：为什么深度学习抓取比纯几何方法受欢迎？
   **A**：现实物体形状、材质和遮挡复杂，解析建模困难。数据驱动方法能从大规模数据中学习可抓区域和姿态，但兜底仍需稳定性与碰撞检查。

3. **Q**：夹是不是越紧越好？
   **A**：不是。夹力过大会损坏易碎物体、增加能耗并造成接触不稳定；应根据质量、摩擦、接触面积和材质设定，并用触觉检测滑移。

4. **Q**：为什么操作任务需要力/阻抗控制？
   **A**：纯位置控制在接触后会产生不受控内力，稍有误差就可能压坏物体或卡住。力/阻抗控制能让机器人顺应环境约束。

5. **Q**：抓取失败后应该怎么恢复？
   **A**：根据失败类型选择微调夹力、重新定位、换抓取点、换视角或转人工；系统需要能检测失败而不是一味继续搬运。

<!-- course-full-migration:phyai:15-工业机器人控制课程-b06243ee -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 15-工业机器人控制课程 · 空间运动及轨迹规划

工业机器人控制
宾夕法尼亚大学博士生
刘 超 主讲人
——第二讲: 空间运动及轨迹规划

1. 空间运动
任务:抓娃娃
控制手爪:
初始状态
抓娃娃状态
如何描述手爪的状态?

1. 空间运动
 手爪是刚体
 在三维空间里描述刚体的运动

• 刚体
• 理想刚体(rigid body)是一种有限尺寸,可以忽略形变的固体。
[维基百科]
1. 空间运动

1. 空间运动 – 复习
 高一物理知识复习
• 参考系:为了确定物体的位置和描述物体运动而被选作参考的物体或物体系。
• 坐标系:为了定量地描述物体的位置及位置的变化,需要在参考系上建立适当的坐标系。
• 运动的合成与分解:平行四边形原则
v1
v2
v12

1. 空间运动 – 质点运动
• 质点在空间中的运动
• 坐标系:正交坐标系
p = pxi + pyj + pzk
x
y
z
p
px
pz
py
• i、 j、 k 分别是沿x轴,y轴,z轴的单位向量
满足如下关系:
i = j × k, j = k × i,k = i × j
• 点p在空间中可被[px, py, pz]T∈ R3完全描述
如果有N个质点p1、p2、......、pN,需要3N个变量来描述
这个系统
状态向量

1. 空间运动 – 约束
• 对于多个质点组成的系统,一般都会有约束存在
不等式约束
p1
p2
p3
l12
l13
l23

1. 空间运动 – 自由度
• 自由度指的是力学系统的独立坐标的个数。   [维基百科]
p1
p2
p3
l12
l13
l23
刚体自由度是6
3个平动 3个转动
自由度需要在在特定参考系下描述
x和y并不是相互独立

1. 空间运动 – 约束的分类
• 完整约束
• 形式为                           的约束
• 非完整约束
• 不是完整约束的约束
p1
p2
p3
l12
l13
l23

2. 轨迹规划
初始状态和目标状态
中间状态
光滑要求
系统阶数

2. 轨迹规划
一维空间运动

2. 轨迹规划

2. 轨迹规划
• 高中知识复习 – 匀速直线运动
轨迹
0
b
T
t
x
• 运动的合成与分解
质点 刚体需要考虑姿态

2. 轨迹规划 – 变分法
已知:
求:一条光滑的轨迹
n是系统的阶数

2. 轨迹规划 – 变分法
欧拉-拉格朗日方程
必要条件
用多项式来设计一条轨迹

2. 轨迹规划 – 最短距离
0
x0
T
t
x
xT
运用欧拉-朗格朗日方程
最优轨迹

2. 轨迹规划 – 分类
minimum velocity
minimum acceleration
minimum jerk
minimum snap
minimum crackle
minimum pop

2. 轨迹规划 – 最短距离
0
x0
T
t
x
xT
运用欧拉-朗格朗日方程
最优轨迹

2. 轨迹规划 – 最小加速度
minimum acceleration

2. 轨迹规划 – 最小加速度
已知:
求:
minimum acceleration

2. 轨迹规划 – 最小加速度

2. 轨迹规划 – 多目标点规划

2. 轨迹规划 – 多目标点规划
minimum acceleration
已知:
求:

2. 轨迹规划 – 多目标点规划
分解成多段轨迹
并保证平滑过渡
对于任意n,如何保证轨迹平滑过渡?

2. 轨迹规划 – 多目标点规划
分解成多段轨迹
并保证平滑过渡

2. 轨迹规划
以上内容都是针对一维运动,根据高中学到的运动的合成与分解,很容易扩展到多维运动。

3. 总结
DoF Constraint

结语
感谢各位聆听
Thanks for Listening

<!-- course-full-migration:phyai:15-工业机器人控制课程-4462936e -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 15-工业机器人控制课程 · 工业机器人控制_EXTRA_人工势场运动规划

工业机器人控制
翁禹来主讲人
宾夕法尼亚大学机器人研究生
---人工势场运动规划

1. 复习:雅克比矩阵

1. 复习:机械臂静力学

2. 机械臂的运动规划

2. 机械臂的运动规划: 人工势场

2. 人工势场:启发一

2. 人工势场:启发二

2. 人工势场:总体思想

3. 人工势场:两种势

3. 人工势场:机械臂

4. 吸引势场:圆锥曲面

4. 吸引势场:抛物面

5. 排斥势场:总体思想

5. 排斥势场:解析表达

5. 排斥势场:排斥力

5. 排斥势场:排斥力曲线

6. 人工势场:势力合成与转化

6. 人工势场:机械臂路径规划步骤

6. 人工势场:机械臂路径规划伪代码

7. 人工势场:移动机器人应用演示

7. 人工势场存在问题:局部最小

7. 局部最小解决方案:导航函数

7. 局部最小解决方案:混合方法

8. 附加编程题
• 基本分20分,应用人工
势场法避障
• 附加分(最高20分)
应用基于搜索的路径规
划,如A*(最高10分)
应用基于采样的路径规
划,如RRT*(最高10分)
• 可以选择该附加编程题
总分加入最差一次作业
成绩 OR 总分对半各加
入最差两次作业成绩

在线问答
Q&A

结语
感谢各位聆听
Thanks for Listening

<!-- course-full-migration:phyai:15-工业机器人控制课程-e24c7ba4 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 15-工业机器人控制课程 · 第九讲_动力学-质量和惯性 (1)

工业机器人控制
宾夕法尼亚大学博士生
刘 超主讲人
——第九讲:动力学 – 质量和惯性

1. 复习 – 牛顿第二定律
牛顿第二定律:
动能
势能

1. 复习 – 动力学方程

2. 质量和质心 – 微元法

2. 质量和质心
...

2. 质量和质心
...

2. 质量和质心
...

3. 惯性张量 – 转动惯量复习
...

3. 惯性张量 – 惯性矢量
...
Inertial vector of 这个系统 S relative to O for ෝna

3. 惯性张量 – 惯性积和惯性矩
x
y
惯性矩 (Moment of Inertia)
惯性积 (Product of Inertia)
y
x

3. 惯性张量 – 惯性积和惯性矩
...

3. 惯性张量 – 惯性积和惯性矩
If ෝna = ෝnb, Iab = Iaa = Ia
...

3. 惯性张量 – 惯性矩阵
Ƹc1
Ƹc2
Ƹc3
...

3. 惯性张量 – 惯性矩阵
ቊ1 j = k 0 j ≠ k
Ƹc1
Ƹc2
Ƹc3
...

3. 惯性张量 – 惯性矩阵
= ቊ1 j = k 0 j ≠ kƸc1 Ƹc2
Ƹc3
...
Inertial Matrices of 这个系统 relative to O for C
与基坐标系相关
与基坐标系无关

3. 惯性张量
a
b
y = b a x
m

3. 惯性张量 – 并矢 (Dyads)
线性运算符
ොe1
ොe2
ොe3

3. 惯性张量 – 并矢 (Dyads)
线性运算符
ොe1
ොe2
ොe3
与基坐标系无关

3. 惯性张量 – 双积 (Dyadics)
线性运算符
Dyadics

3. 惯性张量 – Unit Dyadics
ොe1
ොe2
ොe3

3. 惯性张量 – Inertia Dyadics
连续系统
Inertia dyadic
measured from point O

4. 动能 – 柯尼希定理
...

4. 动能 – 柯尼希定理
全部质量集中在
质心时质心的动能
各质点相对于质心
运动的动能
...

4. 动能 – 柯尼希定理
...

4. 动能 – 柯尼希定理
连续系统
...
Moment of inertia dyadic of S
measured from center of mass C

5. 平行轴定理,惯性主轴与主惯性矩
...

5. 平行轴定理,惯性主轴与主惯性矩
...

5. 平行轴定理,惯性主轴与主惯性矩
a
b
c
m
Ƹc1
Ƹc2
Ƹc3

5. 平行轴定理,惯性主轴与主惯性矩
平行于
惯性主轴
主惯性矩
ොe1
ොe2
ොe3
特征值和特征向量

5. 平行轴定理,惯性主轴与主惯性矩
• 惯性矩阵是对称阵
• 惯性矩阵是正定阵,主惯性矩都大于0
• 当观测点O与质心重合,主惯性矩最小
• 一定存在3个正交的主惯性轴
• 当参考系的轴与3个主惯性轴重合时,惯性积为0,惯性矩为主惯性矩
• 主惯性矩与参考系无关
ොe1
ොe2
ොe3

6. 总结
Center of Mass Inertia

感谢聆听
Thanks for Listening

<!-- course-full-migration:phyai:15-工业机器人控制课程-86ee6050 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 15-工业机器人控制课程 · 第十一讲 线性系统 (1)

工业机器人控制
宾夕法尼亚大学博士生
刘 超主讲人
——第十一讲:线性系统控制

1. 回顾
1.  找一条轨迹
2. 如何控制各个关节
使手爪运动到娃娃的上部
3. 设计一个控制器
4. 如果有些参数未知

1. 回顾
• 轨迹规划
• 刚体运动
• 机械臂运动学
• 机械臂动力学
• 控制
保证系统按照你的期望运动

向量空间 V, F, ⨁, ⨀
• V向量集合
• F, +,∙ 域
• ⨁: V × V → V 向量加法
• ⨀: F × V → V 标量乘法
• 向量加法性质
• 结合律 ∀x, y, z ∈ V, x⨁ y⨁z = (x⨁y)⨁z
• 交换律 ∀x, y ∈ V, x⨁y = y⨁x
• 单位元 ∃∈ V, ∀x ∈ V, x⨁e = x
• 逆元素 ∀x ∈ V, ∃ ⊖ x ∈ V, x ⊕ ⊖ x = e
• 标量乘法性质
• 结合律 ∀a, b ∈ F, x ∈ V, a⨀ b⨀x = (a ∙ b)⨀x
• 单位元 ∀x ∈ V, 1⨀x = x
• 标量乘法对向量加法的分配律 ∀a ∈ F, ∀x, y ∈ V, a⨀ x⨁y = (a⨀x)⨁(a⨀y)
• 标量乘法对域加法的分配律 ∀a, b ∈ F, ∀x ∈ V, a + b ⨀ x = (a ⨀ x)⨁(b ⨀ x)
• V 向量集合
• +: V × V → V
• 单位元 0
• F 实数域
2. 线性空间

线性映射
• f: V → W
• ∀u, v ∈ V, f u + v = f u + f(v)
• ∀a ∈ F, v ∈ V, f av = af(v)
• f: Rn → Rm, A ∈ Rn×m, ∀x ∈ Rn, f x ≔ Ax
矩阵特征值和特征向量
• A ∈ Rn×n
• Av = λv, where v ∈ Rn and λ ∈ R
• det λI − A = 0
2. 线性空间

3. 线性系统
• 系统分类
• 连续系统 ሶx t = f(x(t)) vs  离散系统 xk+1 = fk(xk)
• 线性系统 ሶx t = Ax(t) vs 非线性系统 ሶx t = f(x t )
• 时不变系统 ሶx t = Ax(t) vs 时变系统 ሶx t = A(t)x(t)
• 自治系统 ሶx t = f(x t ) vs  非自治系统 ሶx t = f x t + u
• 线性时不变自治系统 (Linear Time Invariant (LTI) Autonomous system)
• ሶx t = Ax(t)

系统平衡点 ሶx = 0
If x = x∗, then x 再也不会发生变化.
3. 线性系统

李雅普诺夫稳定
对于∀ε > 0,均存在δ = δ t0, ε > 0使得对所有满足 x0 − x∗ < δ的x0,只要t ≥ t0,就有
x(t) − x∗ < ε, 那么x∗称作李雅普诺夫稳定(简称稳定)。
平衡点
3. 线性系统

对于∀ε > 0,均存在δ = δ t0, ε > 0使得对所有满足 x0 − x∗ < δ的x0,只要t ≥ t0,就有
x(t) − x∗ < ε, 那么x∗称作李雅普诺夫稳定(简称稳定)。
• 系统状态会始终处于平衡点附近
• 系统状态在平衡点附近的扰动是有界的
• 系统是否能到达平衡点?
• 未来是否会一直处于平衡点?
3. 线性系统
李雅普诺夫稳定
平衡点

渐进稳定
x∗是李雅普诺夫稳定,且存在δ > 0,使得对所有满足 x0 − x∗ < δ的x0 , lim t→∞ x t = x∗ ,那么称x∗ 为渐进稳定。
多快?
3. 线性系统
平衡点

指数稳定
x∗是渐进稳定,且存在α, β, δ > 0,使得对所有满足 x0 − x∗ < δ的x0,只要t ≥ t0 ,就有 x t − x0 ≤
α x t − x0 e−βt,那么称x∗为指数稳定。
3. 线性系统
平衡点

Local vs Global
3. 线性系统
平衡点
全局李雅普诺夫稳定
全局渐进稳定
全局指数稳定
∀x0李雅普诺夫稳定
渐进稳定
指数稳定

线性时不变自治系统 (Linear Time Invariant (LTI) Autonomous system)
ሶx t = Ax(t) or ሶx = Ax x ∈ Rn A ∈ Rn×n
• x t = eAtx0
• 渐进稳定 ⟺ A特征值的实部均为负数
• 渐进稳定 ⟺ 指数稳定
3. 线性系统

4. Model-Based Control
一阶系统问题
• x 状态变量 u 系统输入
• 模型 ሶx = u
• 期望运行轨迹 xdes(t)
方法
• 定义误差 e t = xdes t − x(t)
• 控制e(t)指数收敛到0
控制策略
• u = ሶxdes t + Kpe(t) Kp ≻ 0
• ሶe + Kpe = 0 平衡点e = 0是指数稳定 LTI system ሶx = Ax

二阶系统问题
• x 状态变量 u 系统输入
• 模型 ሷx = u
• 期望运行轨迹 xdes(t)
方法
• 定义误差 e t = xdes t − x(t)
• 控制e(t)指数收敛到0
控制策略
• u = ሷxdes t + Kpe t + Kd ሶe(t) Kp ≻ 0 Kd ≻ 0
• ሷe + Kd ሶe + Kpe = 0 平衡点e = 0是指数稳定
ሷe = −Kd ሶe − Kpe
ሶe = ሶe
ሶe
ሷe = 0 I −Kp −Kd e ሶe
4. Model-Based Control

轨迹跟踪 xdes(t)
PD Control
• 模型 ሷx = u
• u = ሷxdes t + Kpe t + Kd ሶe(t) Kp ≻ 0 Kd ≻ 0
• ሷxdes t 前馈单元
• Kpe t 比例单元 弹簧(电容)响应
• Kd ሶe(t) 微分单元 杠杆(电阻)响应
PID Control
• u = ሷxdes t + Kpe t + Kd ሶe t + Ki ׬0
t
e τ dτ Kp ≻ 0 Kd ≻ 0 Ki ≻ 0
• Ki ׬0
t
e τ dτ 积分单元 消除稳态误差
4. Model-Based Control

轨迹跟踪 xdes(t)
• 动力学模型 m ሷx t + b ሶx t + kx(t) = u
• u = m ሷxdes t + Kpe t + Kd ሶe t + b ሶx t + kx(t)
• Servo-based component
• PD or PID 反馈控制消除误差
• 与模型无关
• Model-based component
• 消除系统动力学
• 基于模型
ሷe + Kd ሶe + Kpe = 0
4. Model-Based Control

优点
• 控制策略分成两部分,一部分依赖模型,另一部分不依赖模型
• 增益(Kp, Ki, Kd)有广泛的适用性,并不依赖模型
缺点
• 依赖参数动力学模型 m ሷx t + b ሶx t + kx t = u 准确性
• u = ෝm ሷxdes t + Kpe t + Kd ሶe t + ෠b ሶx t + ෠kx(t)
• ሷe + Kd ሶe + Kpe =
m
ෝm − 1 ሷx +
b− ෠b
ෝm ሶx +
k−෠k
ෝm x ≠ 0
模型完美 模型有误差
e(t) 有界
有界
4. Model-Based Control

5. PID参数调节
增益调节
边际稳定稳定 不稳定

阶跃响应
时域性能指标
超调量
稳态
上升时间 稳态时间
5. PID参数调节

Kp
5. PID参数调节

5. PID参数调节
Kd

5. PID参数调节
Ki

参数增大 Kp Kd Ki
上升时间 下降 无 上升
超调量 上升 下降 上升
稳态时间 无 下降 上升
稳态误差 下降 无 消除
没有调节参数的绝对标准
针对典型系统,有大概指南
5. PID参数调节

控制器 Kp Kd Ki
P 0.5Ku
PD 0.8Ku KpTu/8
PID 0.6Ku KpTu/8 2Kp/Tu
齐格勒-尼科尔斯方法
• 令Kd = Ki = 0
• 增大Kp 直至系统开始震荡,记录此时增益为Ku
• 找到震荡周期Tu
5. PID参数调节

6. 总结
Dynamics

感谢聆听
Thanks for Listening

<!-- course-full-migration:phyai:15-工业机器人控制课程-a1ea16d1 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 15-工业机器人控制课程 · 第十四讲_力控制 (1)

工业机器人控制
宾夕法尼亚大学博士生
刘 超主讲人
——第十四讲:力控制和混合控制

1. 约束系统的控制问题
• 轨迹规划
• 关节空间 qdes(t)
• 工作空间 pdes(t)
• 动力学模型
• 关节空间 M q ሷq + C q, ሶq ሶq + N q, ሶq = τ
• 工作空间 ෩M q ሷx + ሚC q, ሶq ሶx + ෩N q, ሶq = F
• 控制
• Computed torque
• Augmented PD control
• Adaptive control when some parameters are not known
A q ሶq = 0
普法夫约束
Pfaffian constraints

1. 约束系统的控制问题
• 普法夫约束
• A q ሶq = 0
• If A q ሶq = 0 ⟺ h q = 0
完整约束 (Holonomic constraint)
• Otherwise
非完整约束 (Nonholonomic constraint)
x
y
l
(x, y)
x y ሶx ሶy = 0
x2 + y2 = l2
θ
− ሶx sin θ + ሶy cos θ = 0

1. 约束系统的控制问题
• 普法夫约束
• A q ሶq = 0
• If A q ሶq = 0 ⟺ h q = 0
完整约束 (Holonomic constraint)
• Otherwise
非完整约束 (Nonholonomic constraint)
• 力控制
• 控制手爪的运动,同时施加相应的力
• e.g. 工业机器人进行装配操作
M. H. Raibert, J. J. Craig, 1981

2. 力控制
• M q ሷq + C q, ሶq ሶq + N q, ሶq = τ
• M q ሷq + C q, ሶq ሶq + N q, ሶq + JT q Ftip = τ
• 机器人处于静止或者移动缓慢
M q ሷq + C q, ሶq ሶq 被无视
• N q, ሶq + JT q Ftip = τ
• 控制:τ = N q, ሶq + JT q Fdes
• 需要位置反馈计算N q, ሶq 和JT q
• 开环力控制
Ftip

2. 力控制
• M q ሷq + C q, ሶq ሶq + N q, ሶq = τ
• M q ሷq + C q, ሶq ሶq + N q, ሶq + JT q Ftip = τ
• 控制:τ = N q, ሶq + JT q Fdes
• 需要位置反馈计算N q, ሶq 和JT q
• 开环力控制
• 力反馈控制
• 安装力传感器
• τ = N q, ሶq + JT q Fdes + Kfp Fdes − Ftip + Kfi ׬ Fdes − Ftip dt
• PI控制消除稳态误差
• 没有微分项
• 并没有准确的动力学模型描述τ和Ftip的关系
• 力传感器的数据噪声比较大
Ftip

3. 约束系统的动力学模型和控制
k个约束 hj q1, q2, ⋯ , qn = 0 j = 1,2, ⋯ k
找到一组φ ∈ Rn−k和映射f: Rn−k → Rn s.t. q = f(φ)
hj f1(φ), f2(φ), , ⋯ , fn(φ) = 0 j = 1,2, ⋯ k
跟踪轨迹φd(t),同时对一个表面施加力
h q = 0
τN = Σλj∇hj(q) normal force applied against the surface
不做功
控制手爪的运动,同时施加力
任务
τN ∙ ሶqΔt = Σλj∇hj θ ∙ ሶqΔt = Σλj
∂hj
∂q ሶq Δt = Σλj
d
dt h q Δt = 0

3. 约束系统的动力学模型和控制
找到一组φ ∈ Rn−k和映射f: Rn−k → Rn s.t. q = f(φ)
hj f1(φ), f2(φ), , ⋯ , fn(φ) = 0 j = 1,2, ⋯ k
ሶq =
∂f
∂φ
ሶφ ሷq = ∂f ∂φ ሷφ + d dt ( ∂f ∂φ) ሶφ
M q ሷq + C q, ሶq ሶq + N q, ሶq = τ
M q ∂f ∂φ ሷφ + C q, ሶq ∂f ∂φ + M q d dt ∂f ∂φ ሶφ + N q, ሶq = τ
J =
∂f
∂φ 等式两边同时乘以JT
෩M φ ሷφ + ሚC φ, ሶφ ሶφ + ෩N φ, ሶφ = F 找到了一组新的广义坐标φ使得系统满足约束

3. 约束系统的动力学模型和控制
M q ሷq + C q, ሶq ሶq + N q, ሶq = τ
M q ∂f ∂φ ሷφ + C q, ሶq ∂f ∂φ + M q d dt ∂f ∂φ ሶφ + N q, ሶq = τ
J = ∂f ∂φ 等式两边同时乘以JT
෩M φ ሷφ + ሚC φ, ሶφ ሶφ + ෩N φ, ሶφ = F
只需要考虑沿表面的运动,因为垂直于表面没有运动,即始终与表面接触
Task:
• Position control φd(t)
• Force control τN = Σλj∇hj(θ)

3. 约束系统的动力学模型和控制
෩M φ ሷφ + ሚC φ, ሶφ ሶφ + ෩N φ, ሶφ = F
Task:
• Position control φd(t)
• Position control law: Fφ = ෩M φ ሷφd + Kpeφ + Kd ሶeφ + ሚC φ, ሶφ ሶφ + ෩N φ, ሶφ
• eφ t = φdes t − φ(t)
• F = JTτφ ⟹ τφ
• Force control τN = Σλj∇hj(θ)
• 不影响位置控制,只是任务要求
• Control law: τ = τφ + Σλj∇hj(θ)
• 需要知道机器人模型以及任务模型
• 施加的力是开环控制,因此无法纠正模型误差、传感器噪声等

3. 约束系统的动力学模型和控制
αθ1
θ2
n
l
n = sin α −cos α
p
h θ = p − l 0 ∙ n = 0 p = p(θ1, θ2) l1 l2
∇h θ = −l1 cos θ1 − α − l2 cos(θ1 + θ2 − α) −l2 cos(θ1 + θ2 − α) φ
θ = f φ s.t. h f φ = 0 运动学逆解
挑战:φ不好找

4. 约束系统拉格朗日运动学方程
• A q ሶq = 0 independent constraints
• Constraint force Γ = AT(q)λ λ ∈ Rk
• For holonomic constraints h q = 0, Γ =
∂h
∂q
T
λ
• 不做功
• 拉格朗日运动学方程
•
d
dt
∂L
∂ ሶq −
∂L
∂q + AT q λ = F ⟹ M q ሷq + C q, ሶq ሶq + N q, ሶq + AT q λ = F
• A q ሶq = 0 ⟹ A q ሷq + ሶA q ሶq = 0
• AM−1AT λ = AM−1 F − C ሶq − N + ሶA ሶq ⟹ λ = AM−1AT −1 (AM−1 F − C ሶq − N + ሶA ሶq)

• q1 = x, q2 = y, q3 = θ
• 约束
• h1 q = y − R = 0
• h2 q = x − Rθ = 0
•
∂h1
∂q1
∂h1
∂q2
∂h1
∂q3
∂h2
∂q1
∂h2
∂q2
∂h2
∂q3
ሶq1
ሶq2
ሶq3
= 0 1 0 1 0 −R ሶq1 ሶq2 ሶq3 = 0 0
• 约束力
• A q Tλ = 0 1 1 0
0 −R
λ1
λ2
• T =
1
2 m ሶx2 + ሶy2 + 1 2 I ሶθ2 V = −mg(x sin α − y cos α)
•
m 0 0
0 m 0
0 0 1 2 mR2
ሷx
ሷy
ሷθ
+
−mg sin α
mg cos α
0
+
0 1
1 0
0 −R
λ1
λ2 =
0
0
0
⟹ λ1, λ2
4. 约束系统拉格朗日运动学方程
m I
R θ
α
x
A(q)
y

5. 混合控制
• 位置/力控制
• 解耦
• 能够解耦的前提是位置控制和力控制不同时在一个自由度上

5. 混合控制
• V = (ωx, ωy, ωz, vx, vy, vz) F = (mx, my, mz, fx, fy, fz)
• 自然约束 (Natural Constraints)
• 环境决定的约束
• e.g. ωx = 0, ωy = 0, vz = 0 mz = 0, fx = 0, fy = 0
• 人工约束 (Artificial Constraints)
• 人工确定的约束
• mx = 0, my = 0, fz = F > 0 控制手爪始终贴在工作表面上
• ωz = 0, vx = v, vy = 0 控制手爪沿x方向运动
• S = diag(s11, s22, s33, s44, s55, s66)
• Velocity selection SV
• Force selection I − S F
xs ys
zs
xb
yb zb

5. 混合控制
• V = (ωx, ωy, ωz, vx, vy, vz) F = (mx, my, mz, fx, fy, fz)
• 自然约束 (Natural Constraints)
• 环境决定的约束
• e.g. ωx = 0, ωy = 0, vz = 0 mz = 0, fx = 0, fy = 0
• 人工约束 (Artificial Constraints)
• 人工确定的约束
• mx = 0, my = 0, fz = F > 0 控制手爪始终贴在工作表面上
• ωz = 0, vx = v, vy = 0 控制手爪沿x方向运动
• 速度自然约束普法夫约束形式 A q V = 0
• 约束系统的拉格朗日运动学方程 ෩M q ሷx + ሚC q, ሶq ሶx + ෩N q, ሶq + AT q λ = F
• λ = A ෩M−1AT −1 (A ෩M−1 F − ሚC ሶx − ෩N + ሶAV)
• P q = I − AT A ෩M−1AT −1 A ෩M−1
xs ys
zs
xb
yb zb

5. 混合控制
• V = (ωx, ωy, ωz, vx, vy, vz) F = (mx, my, mz, fx, fy, fz)
• 自然约束普法夫约束形式 A q V = 0
• 约束系统的拉格朗日运动学方程 ෩M q ሷx + ሚC q, ሶq ሶx + ෩N q, ሶq + AT q λ = F
• λ = A ෩M−1AT −1 (A ෩M−1 F − ሚC ሶx − ෩N + ሶAV)
• P q = I − AT A ෩M−1AT −1 A ෩M−1 rank 6 − k
• P q F = ෩M q ሷx + ሚC q, ሶq ሶx + ෩N q, ሶq
• I − P q F = AT q λ
• I − P(q) 将任意F映射到垂直于速度自然约束的子空间内
• 运动控制和力控制可以分别控制
xs ys
zs
xb
yb zb

5. 混合控制
• 自然约束普法夫约束形式 A q V = 0
• 约束系统的拉格朗日运动学方程 ෩M q ሷx + ሚC q, ሶq ሶx + ෩N q, ሶq + AT q λ = F
• λ = A ෩M−1AT −1 (A ෩M−1 F − ሚC ሶq − ෩N + ሶAV) ∈ Rk
• P q = I − AT A ෩M−1AT −1 A ෩M−1 rank 6 − k
• I − P(q) rank k 将任意F映射到垂直于速度自然约束的子空间内
• 运动控制和力控制可以分别控制
• 运动控制:
Fx = P q ෩M q ሷxd + Kpex + Kd ሶex + ሚC q, ሶq ሶx + ෩N q, ሶq 计算扭力形式
• 力控制:
FN = I − P q ෩M q ሷx + ሚC q, ሶq ሶx + ෩N q, ሶq + Fdes + Kfp Fdes − Ftip + Kfi ׬ Fdes − Ftip dt
• τ = JT(Fx + FN)
xs ys
zs
xb
yb zb

5. 混合控制
• 混合控制
• 运动控制:
• Fx = P q ෩M q ሷxd + Kpex + Kd ሶex + ሚC q, ሶq ሶq + ෩N q, ሶq 计算扭力形式
• 力控制:
• FN = I − P q ෩N q, ሶq + Fdes + Kfp Fdes − Ftip + Kfi ׬ Fdes − Ftip dt
• τ = JT(Fx + FN)
• 难点
• 精确的动力学模型和环境模型
• 力传感器
• 运动控制和力控制的设计
• 实时的环境监测
• 减小增益使控制器不那么激进并且更包容
• 添加被动柔性

6. 阻抗控制
• 阻抗 (Impedance)
• 末端运动的改变与干扰力的关系
• 理想运动控制:high impedance → 力的干扰几乎不会影响运动
• 理想力控制:low impedance → 运动的扰动几乎不会影响力的控制
• 需要手爪表现出质点、弹簧和阻尼的特征,比如很多触觉设备
f
m ሷx + b ሶx + kx = f
b
ms2 + bs + k X(s) = F(s)
拉普拉斯变换
Z s = F(s)/X(s) 阻抗,与频率有关:
• 弹簧主导低频
• 质量主导高频
Y s = Z−1 s = X(s)/F(s) Admittance 导纳

f
b
6. 阻抗控制
Z s = F(s)/X(s) Y s = Z−1 s = X(s)/F(s)
• 理想运动控制:high impedance → 力的干扰几乎不会影响运动
• ∆X = Y∆F 低admittance 高impedance
• 理想力控制:low impedance → 运动的扰动几乎不会影响力的控制
• ∆F = Z∆X 高admittance 低impedance
• 目标就是设计这样一个控制器,使系统具有类似的行为能力
• M′ ሷx + B′ ሶx + K′x = Fext 工作空间
• M′, B′, K′ 虚拟的质量(mass)、阻尼(damping)和刚度(stiffness)
• Impedance control: 测量运动x,通过Z(s),调整力Fext
• Admittance control: 测量力Fext,通过Y s ,调整运动x

6. 阻抗控制
Z s = F(s)/X(s) Y s = Z−1 s = X(s)/F(s)
• ෩M q ሷx + ሚC q, ሶq ሶx + ෩N q, ሶq = F
• M′ ሷx + B′ ሶx + K′x = Fext
• Impedance control: 测量运动x,通过Z(s),调整力Fext
• 测量运动
• 能够准确控制关节力矩从而施加需要的力
• τ = JT q ෩M q ሷx + ሚC q, ሶq ሶx + ෩N q, ሶq − M′ ሷx + B′ ሶx + K′x
• 可以在手爪出加一个力传感器,实现力的反馈控制
• 加速度 ሷx通常噪声很大,因此经常会忽略 ෩M q ሷx和M′ ሷx
• 一般使用阻抗控制的机械臂比较轻
• K′很大时(stiff environment)不太适用

6. 阻抗控制
Z s = F(s)/X(s) Y s = Z−1 s = X(s)/F(s)
• ෩M q ሷx + ሚC q, ሶq ሶx + ෩N q, ሶq = F
• M′ ሷx + B′ ሶx + K′x = Fext
• Admittance control: 测量力Fext,通过Y s ,调整运动x
• 手腕处检测受到的力Fext
• 调整加速度 ሷx从而产生需要的力
• M′ ሷx + B′ ሶx + K′x = Fext → M′ ሷx = Fext − B′ ሶx − K′x → ሷxdes = M′−1(Fext − B′ ሶx − K′x)
→ ሷqdes ( ሶx = J(q) ሶq)
• M q ሷq + C q, ሶq ሶq + N q = τ
• M′很小 (low-mass environment),很小的力也能产生很大的加速度,不稳定

6. 总结
工业机器人控制

感谢聆听
Thanks for Listening

<!-- course-full-migration:phyai:15-工业机器人控制课程-e0e91cbb -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 15-工业机器人控制课程 · 第十讲 机械臂动力学 (1)

工业机器人控制
宾夕法尼亚大学博士生
刘 超主讲人
——第十讲:动力学 – 机械臂动力学

1. 刚体的动能和势能 – 动能
柯尼希定理
inertia dyadic
or inertia tensor
ොa1
ොa2
ොa3

1. 刚体的动能和势能 – 惯性张量的旋转
ොa1
ොa2
ොa3
መb1
መb2
መb3
A
B
u
Dyadic or tensor

1. 刚体的动能和势能 – 惯性张量的旋转
ොa1
ොa2
ොa3
መb1
መb2
መb3
A
B
惯性主轴
主惯性矩及惯性积

1. 刚体的动能和势能 – 惯性张量的旋转
ොa1
ොa2
ොa3
መb1
መb2
መb3
A
B
惯性主轴
主惯性矩及惯性积
a
bc
m

2. 机械臂动力学方程 – 机械臂动能
平行于第i个坐标系
原点在质心
Inertia matrix

2.机械臂动力学方程 – 机械臂势能
平行于第i个坐标系
原点在质心

2.机械臂动力学方程 – 机械臂动力学方程
平行于第i个坐标系
原点在质心

2.机械臂动力学方程 – 机械臂动力学方程
平行于第i个坐标系
原点在质心

2.机械臂动力学方程 – 机械臂动力学方程
平行于第i个坐标系
原点在质心
Fully actuated robot with n joints and n actuators

2.机械臂动力学方程 – 机械臂动力学方程
连杆绕垂直于平面并经过质心的轴的转动惯量

2.机械臂动力学方程 – 机械臂动力学方程

2.机械臂动力学方程 – 机械臂动力学方程
τ1
τ2

3. 牛顿–欧拉方程 – 牛顿定律
• 牛顿第三定律:作用力与反作用力
• 动量定理
• 物体动量的增量等于其所受合外力的冲量
• FΔt = mΔv ↔ F =
d(mv)
dt = m
dv
dt = ma
• τ =
dH
dt , H →角动量

3. 牛顿–欧拉方程 – 刚体角动量
...

3. 牛顿–欧拉方程 – 刚体角动量
...
质量集中在
质心的角动量
惯性主轴
主惯性矩及惯性积

3. 牛顿–欧拉方程 – 欧拉方程
• 牛顿第三定律:作用力与反作用力
• 动量定理
• 物体动量的增量等于其所受合外力的冲量
• FΔt = mΔv ↔ F =
d
dt (mv) = m
dv
dt = ma
• τ =
dH
dt , H →角动量 不是恒定不变的
ොa1
ොa2
ොa3
መb1
መb2
መb3
A
B
相对于固定在刚体上的坐标系

3. 牛顿–欧拉方程 – 欧拉方程
ොa1
ොa2
ොa3 መb1
መb2
መb3
A
B

3. 牛顿–欧拉方程 – 欧拉方程
ොa1
ොa2
ොa3 መb1
መb2
መb3
A
B
相对于固定在刚体上的坐标系

3. 牛顿–欧拉方程
ොa1
ොa2
ොa3 መb1
መb2
መb3
A
B
相对于固定在刚体上的坐标系

3. 牛顿–欧拉方程 – 机械臂动力学方程
平行于第i个坐标系
原点在质心
• aCi: 连杆i质心的加速的
• aEi: 连杆i末端的加速度 (关节i + 1)
• ωi: 连杆i相对于基坐标系的角速度
• αi: 连杆i相对于基坐标系的角加速度
• gi: 在第i坐标系下表示的重力加速度
• fi: 连杆i − 1作用在连杆i上的力
• τi: 连杆i − 1作用在连杆i上的力矩
• : 从坐标系i + 1到坐标系i的旋转矩阵
• mi: 连杆i的质量
• : 连杆i的惯性矩阵
• ri,Ci: 关节i指向连杆i质心的向量
• ri+1,Ci: 关节i + 1指向连杆i质心的向量
• ri,i+1: 关节i指向关节i + 1的向量

3. 牛顿–欧拉方程 – 机械臂动力学方程
平行于第i个坐标系
原点在质心
已知q, ሶq, ሷq
求f1, f2, ......, fn 和 τ1, τ2, ......, τn
从末端开始
已知
逆向迭代

3. 牛顿–欧拉方程 – 机械臂动力学方程
平行于第i个坐标系
原点在质心

3. 牛顿–欧拉方程 – 机械臂动力学方程
平行于第i个坐标系
原点在质心
从0开始
计算
正向迭代

3. 牛顿–欧拉方程 – 机械臂动力学方程
正向迭代

3. 牛顿–欧拉方程 – 机械臂动力学方程
逆向迭代

4. 一些讨论
• M(q)是 n × n 质量矩阵,对称且正定
• C(q, ሶq)是n × n离心力和哥式力矩阵
• N(q)是n × 1重力矢量
• τ是n × 1驱动力或力矩

4. 一些讨论
ሶM q − 2C(q, ሶq) is skew symmetric

4. 一些讨论
Regressor Parameter
质量
惯性张量
质心

4. 一些讨论
τ1
τ2

6. 总结
Dynamics

感谢聆听
Thanks for Listening

<!-- course-full-migration:phyai:34-深蓝-机器人抓取与操作-47dbe30d -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 34-深蓝-机器人抓取与操作 · L2-1 经典的规划方法

第二章
经典规划控制方法

视频-pick & place
位姿估计 抓取位姿 路径规划*
1 相机系位姿
2 机器人系位姿
1 抓取位姿计算
2 抓取评估和优
化
1 笛卡尔空间点
2 IK求解
3 关节空间插值
*根据实际常见需求有不同的规划方案

p 以机器人抓取为例
3
课程大纲
经典方法
Ch2,3
• 目标位姿估计
• 抓取位姿计算
• 路径规划
• IK解算和关节空间轨
迹生成
监督学习方法
Ch4, 5
• 物体位姿估计
• 抓取姿态学习
• 路径规划
• IK解算和关节空间轨
迹生成
* 监督学习也可学习policy或者端到端
强化学习方法
ch6
• Policy学习
• IK解算和关节空间轨
迹生成(可选)
基于大模型的方法
Ch7,8,9
• VLA模型,支持语言
交互和泛化性
• 分层模型方法

2.1 规划算法

规划算法 – 任务规划
p 任务规划:
• 装配任务
• 派件任务(TSP问题,VRP问题)
p 路径规划:A点到B点的问题
p 轨迹生成和优化
决策 横向 纵向
自动驾驶规划

规划算法 – 路径规划
p 任务规划
p 路径规划:A点到B点的问题
• 笛卡尔直线或者C-space直线(右一)
• 避障问题&环境改变 (右二)
• 路径生成后速度规划(自动驾驶)
p 路径规划算法-全局规划避障
• A到B的路径:因为障碍物的存在,可能无法是一条直线;需要采样、连接和搜索。
p 构型空间(configuration space)和笛卡尔空间
• 在哪个空间里面做local planning
• 一般约束会存在笛卡尔空间
• 需要FK和IK的转换
补充知识:
(1)笛卡尔坐标系在数学中是一种正交坐标系,由法国数学家勒内·笛卡尔引入而得名。
(2)机器人的构型是机器人上每个点的位置的完整表示。包含机器人所有构型的�维空间就是
构型空间(C-space)。机器人某一时刻的构型由其C-space中的一个点表示。
A
B
A
B

规划算法 – 基于采样的规划算法
p Sampling-based planning主要解决非凸的高维空间的搜索
问题
• Single-query:RRT系列基于树结构的方法
• Multi-query:PRM系列基于图的方法
p 碰撞检测
• 因为有障碍物的存在,碰撞检测需要用来确认路径的可行性
A
B

基于树结构的方法:RRT系列
Sampling
Local
planning
Collision
Detection
A
B
x����
C-space planning

Sample a node ����� in the free space
x����
RRT伪代码

x����
x����
Find the nearest node ����� in current tree
RRT伪代码

x����
x��� x����
Grow a new node ���� and path �� from �����
RRT伪代码

x���
x����
��
x����
Do not grow if collision
RRT伪代码

Repeat sampling for n times until the tree
reaches the goal or goal region
RRT伪代码

RRT-Connect算法
p Simple but practically effective
p Grow trees from both start and goal
Taken from CMU RI 16-735, Howie Choset with slides from James Kuffner
RRT-Connect

x���
*
RRT∗伪代码
Probabilistic Completeness
Asymptotic Optimality
Consider � nearing nodes

x���
x0
x1
x2
RRT∗伪代码
Consider � nearing nodes
*

x���
x0
x1
x2
Consider history cost instead of only local information
RRT∗伪代码
*

x���
x0
x1
x2
RRT∗伪代码
Consider history cost instead of only local information
*

x���
x0
x1
x2
Rewire to improve local optimality
RRT∗伪代码
*

x���
x0
x1
x2
RRT∗伪代码
Rewire to improve local optimality
*

*
Generate a random point �����
RRT∗伪代码

Find the nearest nodes ��������
*
RRT∗伪代码
*

Find the node by using a circle with ����� as center.
*
RRT∗伪代码
*

*
Consider all the node inside the circle as ���������� ������.
RRT∗伪代码
*

Compute the cost
RRT∗伪代码
*

Consider history cost instead of only local information
RRT∗伪代码
*

Compare the cost and find the optimal one
RRT∗伪代码
*

Collision checking and pass the collide node
RRT∗伪代码
*

Connect the potential parent and child
RRT∗伪代码
*

Rewire to improve local optimality
RRT∗伪代码
*

Rewire to improve local optimality
RRT∗伪代码
*

Rewire to improve local optimality
RRT∗伪代码
*

Rewire to improve local optimality
RRT∗伪代码
*

• An improvement of RRT
• Asymptotically optimal (under conditions)
Red: RRT
Blue: RRT*
RRT:
RRT*:
RRT与RRT∗

基于图结构的方法:搜索算法A*和Dijkstra
p 图结构的最优路径搜索问题
• 给定空间里面的拓扑图� �, � ,以及起始点��,目标点��
• 找出最优路径
• 机器人应用中,�内部通过node和edge已经完成了采样和local planning

图搜索算法A*和Dijkstra
p 图结构的最优路径搜索问题
• A* : Add heuristic cost to actual cost in Dijkstra

p 解决采样,local planning和拓扑建图问题
p Roadmap可以重复使用,也可以离线提前建好
p 图搜索算法可以自由选择,A*等
p 实践中Roadmap可以和RRT混用
PRM 伪代码
基于图结构的方法: PRM

基于图结构的方法: PRM
p Multi-query: PRM (L. Karvraki)
• Initializing Stage
• Random Sampling
• Connecting collision-free nodes to form a graph using a local
planner
• Query Stage
• Find the nearest nodes for both starting and goal poses
• Find the shortest path on the graph
38
Local Planner

39
基于图结构的方法: PRM
39
p Multi-query: PRM (L. Karvraki)
• Initializing Stage
• Random Sampling
• Connecting collision-free nodes to form a graph using a local
planner
• Query Stage
• Find the nearest nodes for both starting and goal poses
• Find the shortest path on the graph

规划算法扩展
p 其它idea
• Informed RRT*;BIT
• Anytime planner:Should return a valid solution “anytime” later than
the initial solution
• Lazy evaluation:
• RRT with constraints
• Geometric Method: Medial-Axis RRT
p Learning for sampling-based planning
• Neural RRT; MPNet
p Application Note
• 一般来说single-query(树结构算法)比较适合场景变换较快的环
境,multi-query(图结构算法)适合静态场景;
• 树结构算法可以和图结构算法配合,后者作为粗粒度,拓扑关系
变换较小的信息,配合树结构算法使用
Informed RRT*

轨迹生成
位姿估计 抓取位姿 路径规划*
1 相机系位姿
2 机器人系位姿
1 抓取位姿计算
2 抓取评估和优
化
1 笛卡尔空间点
2 IK求解
3 关节空间插值
*根据实际常见需求有不同的规划方案
A
B

Trajectory Generation
p Point to point trajectory
• Polynomial
• 梯形规划和S曲线规划
p Via-point问题
p 多个Via-point规划,样条曲线
p 实践问题
Polynomial
For 0 starting and ending velocity

Trajectory Generation
p Point to point trajectory
• Polynomial
• 梯形规划和S曲线规划
p Via-point问题
p 多个Via-point规划,样条曲线
p 实践问题
梯形曲线规划

Trajectory Generation
p Point to point trajectory
• Polynomial
• 梯形规划和S曲线规划
p Via-point问题
p 多个Via-point规划,样条曲线
p 实践问题
梯形曲线规划
s曲线规划

轨迹优化,插值,样条曲线
p Point to point trajectory
p Via-point问题
• 规划的连续和平衡性
p 多个Via-point规划,样条曲线
• B-spline
• Polynomial-spline: cubic spline
• Natural
• Not a knot
p 实践问题

46
感谢聆听
Thanks for Listening
!

<!-- course-full-migration:phyai:34-深蓝-机器人抓取与操作-1a2d768e -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 34-深蓝-机器人抓取与操作 · L2-3 操作与抓取算法

2.3 机器人抓取和操作方法

 Manipulation的场景,从静态到动态
Manipulation
source: MIT Fundamentals of robotic manipulation and grasping
by Alberto Rodriguez

 从manipulation到grasping
• Grasping是manipulation的子集
• 目前很多研究都是基于静态场景的grasping
 Grasping:
• Restraining an object’s motion through application of forces
and torques at a set of contact points
Manipulation and Grasping
source: MIT Fundamentals of robotic manipulation and grasping
by Alberto Rodriguez

 Contact modeling:往往有较多假设
 Optimization with high dimensional search:grasping
的采样和优化是高维度搜索问题
source: Stanford AA 247B
Grasping的挑战

 Point Contact
• Frictionless:只考虑法向力
• Friction:法向力和摩擦力
✓ Friction cone: the vector space of all possible/admissible forces a point can
apply due to friction (w/o slipping)
 Soft Contact or Patch Contact:
抓取问题-基本概念

 Wrench:
• 简单的说:force and torque
• 对于第i个contact point,wrench表达为w_i (d_i是接触点到
COM的向量)
• Grasp Wrench Space:the set of all possible wrenches that can be
applied to an object through admissible forces at k contact points
抓取问题-基本概念

 Evaluation
• Grasp Closure
• Form Closure:
• Object is kinematically constrained of locked (regardless of surface friction)
• Locked Joint angles for the gripper
• Force Closure:
• For any external wrench, there exist contact wrenches to balance it
• In general: hold harder helps to better closure
• Other Objectives
 Difference of Force and Form Closure:
• Form Closure一般不涉及摩擦力,而Force Closure则将摩擦力考虑在内
• Form Closure一般来说更加严格;实现Form Closure所需的抓取点数量可
能多于实现Force Closure所需的抓取点数量
抓取问题-基本概念
Illustration of form closure and force closure

 Evaluation
• Other Objectives
抓取问题-基本概念
Patch Contact: cost function is just reward for all
of the points in the point cloud, based on how
aligned their normal is to the x-axis of the gripper

Force Closure
 Grasp Wrench Space
 Grasp Wrench Hull
 Computing:
 计算每个contact point的力和力矩
 假设2D场景
 计算force cone,wrench space
 原点是否在内
Grasp Wrench Space Grasp Wrench Hull

Force Closure
 Force closure:
• if the composite wrench cone contains the entire wrench space,
so that any external wrench w on the body can be balanced
by contact forces fi.
 Force closure quality measure example:
 radius of largest ball (in 6D) that is centered at origin and contained
within the Grasp Wrench Hull
 Magnitude of smallest external wrench that pushes grasp to its limits

 Form closure of a body
• is achieved if a set of stationary constraints prevents all motion of
the body.
• If these constraints are provided by robot fingers, we call this a
form-closure grasp.
• 4 contact points for 2D; 7 contact points for 6D
 The Quality of a Form-Closure Grasp
 Eval计算过程
• 构建每个contact point的关系
• 通过linear prog计算k
 计算案例:
• 如右图*
*图和参数来自modern robotics,
Form Closure

 基于Force-closure评估的抓取计算流程示例
抓取方法简单计算流程

 Multi-finger grasping data
 Grasping with two-finger gripper data
• Planar grasping (rectangle: x,y,w,h,θ)
• 6DoF grasping (more general)
2D Planar Grasping
6DoF Grasping
Multi-finger Grasping
Multi-finger Grasping
More Grasping

Robotic Manipulation-Planar Pushing
 Quasi-static:
• Force balance和slow motion
 Pushing and Sliding
 Planar pushing数据集
数据集:https://web.mit.edu/mcube/push-dataset/; https://web.mit.edu/mcube/omnipush-dataset/index.html

2.4 机器人实用案例

Case Study: Pick-and-place
 问题
• 3D位姿估计-基于RGBD数据,已知物体类别
 流程
• 2D平面抓取问题
• 简单规则生成姿态(无评估)
• 笛卡尔轨迹规划-关节轨迹规划(无避障)
• 抓取
• 笛卡尔轨迹移动
• 放置
 讨论:
• 基于位姿估计-抓取姿态计算的抓取方法
• 技术方案上假设相对较多,泛化性一般
• 符合假设的情况下相对稳定

视频:https://www.youtube.com/watch?v=6J21fj5HIrA
Case Study-理疗按摩
 问题描述
• 通过机器人来执行理疗按摩
 流程
• 视觉识别,2D到3D投影计算
• 轨迹生成
• 规划执行轨迹
• 叠加力控
 讨论:
• 流程偏传统,感知识别方法数据驱动
• 规划控制算法偏传统,要求较高
• 因为跟人接触,对算法和工程稳定性要求较高

 问题描述
• 移除航空元器件上螺孔内部的螺纹
 流程
• 标定-手眼,内参,工具
• 视觉定位,根据孔径推算3D位置
• 机器人路径规划,移动
• 通过力传感器判定进入和接触
• 末端工具启动
• 移出
 讨论:
• 方法比较传统,先验和规则多,泛化能力不好
• 稳定性要求较高,计算精度要求较高
Case Study: Insertion & thread removal

 场景
• 场景控制越好(可以是有限场景集),产品落地难度越小
• 场景越开放(定义模糊),技术方案和测试难度越大,产
品落地的挑战越大
 任务:
• 单一任务还是多个任务
• 硬件产品,还是服务
 精度和可靠性要求
• “非线性”精度要求,决定了能否产品化
• 和场景任务有相关性,场景越开放,精度和可靠性就
越难做到很高
Case Study:讨论
预研 Demo 小批量交付 规模化交付 商业化
产品化研发
 产品和商业化:
• 使用:高频次,或(和),高附加值
• 技术方案成本和可靠性
• 产业链的位置
• 产品迭代:
✓ 能否快速进入MVP和技术迭代
✓ 硬件,本体软件,服务的迭代

• Unified impedance and admittance control
• Modern Control Engineering (Ogata)
• An overview of 3D object grasp synthesis algorithms
• Tutorial: Fundamentals of Robotic Manipulation and Grasping by Alberto Rodriguez, MIT
• Robotic Manipulation Perception, Planning, and Control by Russ Tedrake, MIT
• principles of robot autonomy II Stanford
• Springer Handbook of Robotics – Grasping
• A Mathematical Introduction to Robotic Manipulation
• More than a Million Ways to Be Pushed: A High-Fidelity Experimental Dataset of Planar Pushing
参考资料

21
感谢聆听
Thanks for Listening

<!-- course-full-migration:phyai:34-深蓝-机器人抓取与操作-30d49a15 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 34-深蓝-机器人抓取与操作 · L3 sec3 位姿估计

3.3 物体6D位姿估计

3D位姿估计介绍

位姿估计方法
 问题分类:
• Instance-level
• Categories-level
• Unseen Object
 方法分类(Instance-level) :
• Correspondence-based method
• Template-based method
• Voting-based & Regression-
Based Method
 输入:
• RGB图像
• RGB+Depth
• 3D模型
Vision-based robotic grasping from object localization, object pose estimation to grasp estimation for parallel grippers: a review

位姿估计数据集

BOP: Benchmark for 6D Object Pose Estimation
 BOP Tookit
 BOP Dataset:
• https://bop.felk.cvut.cz/datasets/
• 可以直接使用huggingface cli和toolkit来准备相关数据集
• 部分数据集略有改动
• Data: depth, rgb, model, camera_info, mask
 BOP Format:
• https://github.com/thodan/bop_toolkit/blob/master/docs/bop_datasets
_format.md
 Leaderboard

YCB数据集
 21 YCB objects captured in 92 videos.
 常见物品
 扩展数据集:
• DexYCB,YCB Affordance
• YCB-Sight: A visuo-tactile dataset

位姿估计指标
 Visible Surface Discrepancy (VSD)
 Maximum Symmetry-Aware Surface Distance (MSSD)
 Maximum Symmetry-Aware Projection Distance (MSPD)
 average point distance (ADD)
 average closest point distance (ADD-S)
 其它:
• Intersection-over-Union (IoU) 3D ADD = avg
x∈O
(Rgtx + tgt) − (Restx + test)||
ADDs = avg
x∈O
min
x∈O
(Rgtx + tgt) − (Restx + test)||
https://arxiv.org/pdf/2009.07378

位姿估计指标
 BOP评估方式
• 对VSD,MSSD,MSPD增加threshold
• 然后对相关数据集计算AR,然后取平均

传统方法
 2D Image
• PnP (Perspective-n-Point (PnP) )
• Given 3D points and 2D pixels, as well as their correspondence,
estimate the world frame in camera frame

传统方法
 2D Image
• PnP (Perspective-n-Point (PnP) )
• PnP+RANSAC(Random sample consensus)
• OpenCV solvePnPRansac()

传统方法
 3D PointCloud
• ICP
• pcl::IterativeClosestPoint
ICP Algorithm: Theory, Practice And Its SLAM-oriented Taxonomy

Instance-level Pose Estimation
 Correspondence based method
 Template-Based Methods
 Voting-based & Regression-Based Method

Instance-level
 Correspondence based method
 Template-Based Methods
 Voting-based & Regression-Based Method

PoseCNN
 Pose estimation with RGB Input

PoseCNN
 Model
• Feature Extraction
• Segmentation
• Center point prediction
• Rotation and translation regression

PoseCNN
 Task and Loss:
• Segmentation
• Center point prediction
• regress to the center direction for each pixel
• Hough voting
• Transformation prediction:
• PLoss: pose loss
• SLoss: shape match loss

PoseCNN
 Model
• Feature Extraction
• Segmentation
• Center point prediction
• Rotation and translation regression

DenseFusion
 Pose Estimation with RGB and Depth Image

DenseFusion
 Feature:
• 在分割的物体上,通过CNN和PointNet的编码器分别提取图
像和点云特征
• 在像素坐标下做特征融合(concat)
• 提取全局特征
• 全局特征和局部特征融合(concat)
https://github.com/j96w/DenseFusion/blob/master/lib/network.py

DenseFusion
 Head
• Translation, rotation, confidence
 Loss
 Pose Refinement
• Pose residual estimator

YOLO6D
 Simple and Fast
 feature extraction
• CNN
 Detection architecture
• Prediction 8 bbox points + 1 center point; and Class
• PnP for 3D estimation uses 9 control point correspondences

Category-level
 Example application of category level perception:
• Object detection in autonomous driving:
• Hierarchical categories:
• Car – Truck, SUV, Sedan, etc;
 Category-level pose estimation
• 针对同类物体估计位姿(例如,杯子)
• generalizing to objects within established categories

Category-level
 Category-level pose estimation
• 针对同类物体估计位姿(例如,杯子)
• generalizing to objects within established categories

Category-level Pose Estimation: NOCS
 NOCS:
• Represent a category of objects
• Normalized Object Coordinate Space
• Predict NOCS map (x, y, z)

Category-level Pose Estimation: NOCS
 Loss:
• Mask RCNN loss
• NOCS
 Model:
• Built on top of Mask RCNN
• Mask RCNN for segmentation
• Head for NOCS map prediction
https://github.com/hughw19/NOCS_CVPR2019

Category-level Pose Estimation: NOCS
 Data generation:
• Mixed Reality data generation
• Real background with sim object
• Rendering with different lighting
https://github.com/hughw19/NOCS_CVPR2019

Unseen Object Pose Estimation
 Input: CAD model, reference image
• No training on novel object
• Non-like category-level which requires training on category,
and alignment if using NOCS
 Traditional:
• template-based, or feature-based method
 Foundation Model
OnePose: One-Shot Object Pose Estimation without CAD Models

Foundation Model
 Foundation Pose
 SAM-6D
 FreeZe

Foundation Pose
 Input:
• model-based, where a textured 3D CAD model of the object is
provided;
• model-free, where a set of reference images of the object is provided
 Good Performance in these tasks
• model-based, model-free;
• Pose estimation, pose tracking

Foundation Pose
 Pose generation data pipeline
• Hierarchical LLM from data generation
• 1. LLM Prompt for object description
• 2. LLM description for texture generation
• Physics engine for rendering

Foundation Pose
 Model generation data pipeline
• Neural object rendering
• Pose generation
• Pose selection
https://github.com/NVlabs/FoundationPose/tree/main/learning/models

Pose Estimation for Grasping
 6D object pose estimation
 Grasping pose generation
 Pre-grasping pose
 Path planning and trajectory generation

推荐阅读 & 参考资料
 Deep Learning-Based Object Pose Estimation: A Comprehensive Survey; “https://github.com/CNJianLiu/Awesome-Object-Pose-Estimation”
 Vision-based Robotic Grasping From Object Localization, Object Pose Estimation to Grasp Estimation for Parallel Grippers: A Review
 Challenges for Monocular6D Object Pose Estimation in Robotics
 BOP: Benchmark for 6D Object Pose Estimation
 FoundationPose: Unified 6D Pose Estimation and Tracking of Novel Objects
 DenseFusion: 6D Object Pose Estimation by Iterative Dense Fusion
 Normalized Object Coordinate Space for Category-Level 6D Object Pose and Size Estimation
 PoseCNN: A Convolutional Neural Network for 6D Object Pose Estimation in Cluttered Scenes
 Real-Time Seamless Single Shot 6D Object Pose Prediction
 Computer Vision: A Modern Approach
 https://deeprob.org/w24/projects/project3/, Project 3 PoseCNN

34
感谢聆听
Thanks for Listening

<!-- course-full-migration:phyai:34-深蓝-机器人抓取与操作-caa39b4c -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 34-深蓝-机器人抓取与操作 · L4 sec1 2D Grasping (1)

第四章
Robot Learning and Learning for
Grasping

 以机器人抓取为例
2
课程大纲
经典方法
Ch2,3
• 目标位姿估计
• 抓取位姿计算
• 路径规划
• IK解算和关节空间轨
迹生成
监督学习方法
Ch4, 5
• 抓取姿态学习
• 路径规划
• IK解算和关节空间轨
迹生成
* 监督学习也可学习policy或者端到端
强化学习方法
ch6
• Policy学习
• IK解算和关节空间轨
迹生成(可选)
基于大模型的方法
Ch7,8,9
• VLA模型,支持语言
交互和泛化性
• 分层模型方法

Robot Learning
Learning for Grasping
• Recap grasping problem
• 2D planar grasping
• 6DoF grasping
• Other applications and ideas:
• bin picking, push and grasp, language-guided grasping
• Introduction to dex grasping learning
Imitation Learning
• Behavior Cloning
• Interactive Imitation Learning
• Inverse Reinforcement Learning
• Other Methods
Other Robot Learning Methods and Formulations
• Classic Method
• Learning-based Planning
• Visual Servoing & Visuomotor Policy

4.1. Grasping problem

Grasping Problem
 Term:
• Antipodal Grasping, parallel gripper, dexterous grasping,
multi-finger grasping;
 Problem:
• Gripper: 2D planar grasping; 6DoF grasping
• Multi-finger (hand) grasping
 Learning Input:
• RGB image (and depth image or pointcloud)
• Mesh
• Others:
 Learning Output:
• 2D grasping pose, 6DoF grasping pose
• Control policy
 Practical:
• Pre-grasping
• Path and trajectory planning

4.2. 2D Planar Grasping

2D Planar Grasping
Input:
• RGB image (and depth image)
Output:
• Grasping pose representation as rectangle (x, y, w, h,
theta)
Practical:
• Pre-grasping
• 2D image plane to 3D robot base frame projection
• Depth information is needed

2D Planar Grasping: GG-CNN
Input
• Depth image
Model:
• simple conv2d layers
Output:
• model outputs 4 heads
• Convert to 3 maps (position, angle, width, at pixel level)
https://github.com/dougsm/ggcnn/blob/master/models/ggcnn.py

2D Planar Grasping: GG-CNN
 Loss:
• MSE loss
 Results and evaluation
• Evaluation on real-world experiment.
https://github.com/dougsm/ggcnn/blob/master/models/ggcnn.py

2D Planar Grasping: GR-ConvNet
 Directly regression (similar to GG-CNN)
 GR-ConvNet: Antipodal Robotic Grasping using
Generative Residual Convolutional Neural Network
• RGBD input (works with RGB only)
• Convnet for feature extraction
• 4 head with MSE Loss

2D Planar Grasping: GR-ConvNet
 Model
• Conv2D Blocks (with residual)
• Head:
• Quality
• 2 Angle head
• width
https://github.com/skumra/robotic-grasping/blob/master/inference/models/grconvnet.py

2D Planar Grasping: GR-ConvNet
 Grasp generation
https://github.com/skumra/robotic-grasping/blob/master/inference/grasp_generator.py

2D Planar Grasping: GR-ConvNet
 Loss:
• Smooth L1 loss
 Metrics:
• Success:
• IoU score between the GT rectangle and the predicted grasp rectangle is more
than 25%.
• The grasp orientation of the predicted grasp rectangle and the GT rectangle is
less than 30◦.
https://github.com/skumra/robotic-grasping/blob/master/inference/models/grconvnet.py

2D Planar Grasping: NBMOD
Model
• Input image 416*416
• Output: confidence and (x,y,w,h,theta)
NBMOD: Find It and Grasp It in Noisy Background.
https://github.com/kmittle/Grasp-Detection-NBMOD/blob/main/model.py

2D Planar Grasping: NBMOD
Grasp detection generation process
• From model output to 2D grasping pose (rectangle)
NBMOD: Find It and Grasp It in Noisy Background.
https://github.com/kmittle/Grasp-Detection-NBMOD/blob/main/model.py
https://github.com/kmittle/Grasp-Detection-NBMOD/blob/main/grasp_detect_singlebox.py

2D Planar Grasping: NBMOD
Similar to a detection task
Loss
• Positive samples
• Negative samples
• MSE Regression
NBMOD: Find It and Grasp It in Noisy Background.
https://github.com/kmittle/Grasp-Detection-NBMOD/blob/main/train_grasp.py

2D Planar Grasping: Grasp-Det-Seg
Model
• RPN, Grasp detection, segmentation
• refinement
https://github.com/stefan-ainetter/grasp_det_seg_cnn/blob/main/grasp_det_seg/models/det_seg.py
End-to-end Trainable Deep Neural Network for Robotic Grasp Detection and Semantic Segmentation from RGB

2D Planar Grasping: Grasp-Det-Seg
Loss
• Grasp detection
• Segmentation
• Refinement

2D Planar Grasping
DexNet 2.0
• DexNet 1-4 from Berkeley
• Learning grasp quality: labeled by analytic metrics
• Training dataset contains 6.7 million datapoints and
approximately 21.2% positive examples
• Candidate grasp are sampled using traditional method

2D Planar Grasping
Learning the proposed grasping area, then generate
grasping rectangle
Grasp affordance segmentation task;
GraspSeg dataset.
Segmentation and classification subtask
GraspNet: An Efficient Convolutional Neural Network for Real-time Grasp Detection for
Low-powered Devices

2D Planar Grasping Dataset
Dataset
• Cornell
• 1035 RGB-D images with a resolution of 640 × 480
pixels of 240 different real objects with 5110 positive
and 2909 negative grasps
• Jacquard
• Consists of 54k RGB-D images and annotations of
successful grasping positions based on grasp attempts
performed in a simulated environment. In total, it has
1.1M grasp example
• Grasp Anything
• Synthesis data with language prompt
• Labeling by pretrained model and refinement
• Data generation and labeling is very important for
scaling

2D Planar Grasping Metrics
Annotation label:
• Real-world experiment
• Simulation
• Analytic grasp evaluation
Evaluation metrics:
• Success rate:
• Dataset:
• IoU (>25%) with positive label, and angle difference
(<30deg)*
• Experiment: success / total attempt
*Efficient Grasping from RGBD Images: Learning using a new Rectangle Representation

2D Planar Grasping: Summary
Paradigm:
• Direct: 2D Detection and its variant
• Grasping evaluation
• Other tasks: segmentation, refinement, heatmap,
affordance
Dataset:
• Cornell and Jacquard
• Others
Evaluation metrics:
• Success rate, in simulation and real world
System integration:
• Requires knowledges from previous classes

2D Planar Grasping: Summary
Discussion
• 2D grasping is a sampling (generative) and evaluation
(discriminative) task
• Grasping box regression task could be similar to
detection (NMS is not required though)
• The annotation is very different
Method Summary Pros
GR-ConvNet Direct
regression
Use simple conv network for detection, with
regression problem formulation.
Simple yet effective, good
performance on Cornell
dataset
DexNet2.0 Evaluation Use grasp quality net to evaluate grasping. Early and pioneer work, Use
simulation data at scale
Grasp-Det-Seg Multi-task,
regression
Pipeline to integrate segmentation, grasp
detection and refinement
Multi-task and refinement
for a better pipeline
NBMOD Direct
regression
Use carefully designed network for grasping
detection
Use multi-scale and
attention to improve
grasping

<!-- course-full-migration:phyai:34-深蓝-机器人抓取与操作-dcf1e1f2 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 34-深蓝-机器人抓取与操作 · L4 sec2 6DoF Grasping

4.3. 6DoF Grasping Learning

6DoF Grasping
p2D Planar Grasping
• Output: (x, y, w, h, theta)
• Learning mostly in pixel coordinate
• 2D conv for image feature
• Top view RGBD input
p6DoF Grasping (with gripper)
• Grasping pose: (R, t, w)
• 3D and 6DoF
• Point cloud feature processing (and RGB)
位姿估计 抓取位姿 路径规划*
1 相机系位姿
2 机器人系位姿
1 抓取位姿计算
2 抓取评估和优
化
1 笛卡尔空间点
2 IK求解
3 关节空间插值
*根据实际常见需求有不同的规划方案

6DoF Grasping
p2D Planar Grasping Pipeline
• Feature extraction:
• Conv2D
• Middle level representation
• segmentation, object detection, etc.
• Grasping detection and scoring
• Rectangle detection (similar to object detection, or
regression problem)
• Refinement
p6DoF Grasping Pipeline
• Scene representation:
• Pointnet, NeRF, 3DGS, etc.
• Middle level representation
• Graspness, affordance, reconstruction, segmentation,
etc.
• Grasping detection and scoring
• R, t, w regression and evaluation
• Could be multiple steps
• 3D pose learning is more complicated.
• Refinement

6DoF Grasping
p6DoF GraspNet
• Model
• Grasp Sampling
• Grasp Evaluation
• Grasp Refinement
• Data:
• Simulated training data
• Evaluation
• Real-world robot: Franka 7DoF

6DoF Grasping
pModel
• VAE grasp sampler
https://github.com/jsll/pytorch_6dof-graspnet/blob/master/models/networks.py

6DoF Grasping
pModel
• Grasp evaluator
https://github.com/jsll/pytorch_6dof-graspnet/blob/master/models/grasp_net.py

6DoF Grasping
pModel:
• Iterative grasp refinement
• Compute gradient with evaluator
• P (s = 1 | g + ∆g) > P (s = 1 | g)
pLoss
• VAE Sample: reconstruction and KL divergence loss
https://github.com/jsll/pytorch_6dof-graspnet/blob/master/models/losses.py
https://github.com/jsll/pytorch_6dof-graspnet/blob/master/grasp_estimator.py

6Dof Grasping
p6DoF GraspNet
pDataset
• Training:
• Simulated data, with 3D model from shapenet.
• 7M grasp, 2M successful grasp, 206 objects.
• Data split: 30% positive, 30% negative grasps, and 40%
hard negative grasps, perturbed ±0.6 radians in each
axis and ±3cm to translation
pMetric and Results
• Metrics
• Success rate
• Coverage rate

6DoF Grasping
pGraspNet-1Billion Baseline
pModel:
• Backbone: PointNet++
• Approach Net:
• Approach vector and score
• Cylinder group
• Operation Net
• Grasping parameter
• Tolerance Net
• Grasping quality
pData:
• GraspNet-1B
https://github.com/graspnet/graspnet-baseline

6DoF Grasping
pGraspNet-1Billion Baseline
https://github.com/graspnet/graspnet-baseline/blob/main/models/graspnet.py

6DoF Grasping
pGraspNet-1Billion Baseline
• Model:
• Feature: pointnet++
• Approach net
• Cylinder grouping
https://github.com/graspnet/graspnet-baseline/blob/main/models/modules.py

6DoF Grasping
pGraspNet-1Billion Baseline
• Model:
• Operation net
• Tolerance net
https://github.com/graspnet/graspnet-baseline/blob/main/models/modules.py

6DoF Grasping
pGraspNet-1Billion Baseline
• Dataset
• Metrics:
• AP
• True positive with friction and force-closure metric used
in annotation.
• APμ for different friction
• Results:
https://github.com/graspnet/graspnet-baseline/blob/main/models/modules.py

6DoF Grasping
pFlexLoG
pModel:
• Flexible Guidance Module
• Detection, segmentation, heatmap
• Local Grasp Module
pGrasp:
• grasp representation as (θ, γ, β, w, ∆x, ∆y, ∆z)
pResults:
• GraspNet-1B:
• Scene-level and object-level
• Metric: AP
• Real-world robot
2024: Rethinking 6-Dof Grasp Detection: A Flexible Framework for High-Quality Grasping

6DoF Grasping
pGSNet
pModel:
• ResUNet14 (could be other pointnet)
• Graspness model
• point-wise graspable landscape
• FPS subsample
• Grasp operation model:
• Grasp cylinder (position and direction)
• Grasp cylinder angle, depth, score,
pResults:
• GraspNet-1B:
• Metric: AP
• Real-world robot
2021: Graspness Discovery in Clutters for Fast and Accurate Grasp Detection

6DoF Grasping
pAnyGrasp
pModel:
• Geometric Processing: GSNet
• Temporal Association
pResults:
• Dataset:
• GraspNet-1B+
• Experiment
• Dataset
• Real-world
• Additional
• Bin-picking
• Dynamic grasping
pOthers:
2022 AnyGrasp: Robust and Efficient Grasp Perception in Spatial and Temporal Domains

6DoF Grasping
pASGrasp
pModel:
• Scene Reconstruction Module
• IR input, depth completion task
• Grasp Detection Module:
• Similar to GSNet
• Grasp representation:
• (q, t, R, w)
pResults:
• Synthetic dataset:
• 115k sets of RGB and IR images, along with 1 billion
grasp poses.
• Transparent and specular object
• Real-world robot
•  7-DoF Franka Panda
2024 ASGrasp: Generalizable Transparent Object Reconstruction and 6-DoF Grasp Detection from RGB-D Active Stereo Camera

6DoF Grasping
pGraspNeRF
pModel:
• Scene representation reconstruction
• Volumetric grasp detection
pResults:
• Dataset:
• Simulated data: 473 hand-scaled object meshes, with
417 for training, and 56 for testing
• Real-world robot
pOthers:
• Loss:
• Grasp loss, color loss, geometric loss
• Requires multiple image capturing before grasping
• Effective for transparent and specular objects
GraspNeRF: Multiview-based 6-DoF Grasp Detection for Transparent and Specular Objects Using Generalizable NeRF

6DoF Grasping
pRGBGrasp
pModel:
• Multi-view RGB perception
• Online NeRF
• Grasping Detection
pResults:
• Dataset:
• Simulated data, similar to VGN, 343 object meshes,
split into 303 training and 40 testing object
• Real-world robot
pOthers:
• Requires multiple image capturing before grasping
• Extension work on GraspNeRF, using NeRF and
multi-view RGB for transparent and specular objects
2023: RGBGrasp: Image-based Object Grasping by Capturing Multiple Views during Robot Arm Movement with Neural Radiance Fields

6DoF Grasping
pR2SGrasp
pModel:
• R2S Repairer
• R2S Enhancer
pResults:
• Dataset:
• 256 daily household objects, 500 cluttered desktop
scenes, 64,000 RGB-D images taken from different
views and approximately 14.4 million grasp
annotations
• GraspNet-1B
pOthers:
• Mainly on vision and point cloud sim-real gap
• use R2Sim dataset to train the grasp detector and use
twin datasets based on GraspNet-1B to train our
R2SRepairer.
2024: Real-to-Sim Grasp: Rethinking the Gap between Simulation and Real World in Grasp Detection

6DoF Grasping Dataset
pDataset
• ACRONYM:
• Simulated data, 17.7M parallel-jaw grasps, spanning
8872 objects from 262 different categories
• GraspNet-1Billion
• Real world data, RGBD from Kinect and realsense,
1.2B grasp
• Grasp Anything 6D
• Simulated data generated by 2D image and depth
estimation, 1M point cloud scenes, with comprehensive
grasping prompts, and 200M grasp

6DoF Grasping Metrics
pMetrics:
• AP*
• Success rate
• Completion rate (clutter environment)
pTasks
• Cluttered scene or object-oriented
• Detection and segmentation
• Affordance and graspable area.
• Collision
*GraspNet-1Billion: A Large-Scale Benchmark for General Object Grasping
pPipeline
• Scene representation:
• Pointnet, NeRF, 3DGS, etc.
• Middle level representation
• Graspness, affordance, reconstruction, segmentation,
etc.
• Grasping detection and scoring
• For example: cylinder + angle + depth, direct
regression
• Refinement

6DoF Grasping
pOthers:
• Grasp learning is formulated as a “supervised learning”
problem, rather than a MDP problem in these works.
• Annotation and evaluation (on dataset)
• Directions:
• Transparent object
• Bin-picking or cluttered environment
• Language-guided grasping

6DoF Grasping Summary
Year Summary Pros
6DoF GraspNet 2019 VAE grasp sampler + grasp evaluation + grasp refinement, bridging the traditional
pipeline to 3D DL based method.
Early 3D DL work with full pipeline, including
dataset generation
GraspNet-1B Baseline 2020 Using multiple modules (Approach Net, Tolerance Net, Operation Net), to
decompose the grasping problem into different stage.
Clear problem definition and multi-stage for
regressing the grasping
GSNet 2021 Cascade module and multiple stages for grasping detection. Cascade module
AnyGrasp 2022 Using GSNet and temporal information for grasping Temporal information usage, robust, and
applicable for moving object
GraspNeRF 2023 Using multiple images for NeRF reconstruction, and then conduct grasping detection Address transparence and specular objects
FlexLog 2024 Flexible module for middle-level representation input, including affordance,
detection, segmentation, heatmap.
Convenient for different middle-level
representation
R2SGrasp 2024 Add Real-to-sim method to grasping pipeline Improve the training results of sim data.

<!-- course-full-migration:phyai:34-深蓝-机器人抓取与操作-9c55edaa -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 34-深蓝-机器人抓取与操作 · L5 sec3-4-5 inverse RL and generative IL

5.5. Inverse RL

MDP: Overview
Definitions
• State: s
• Action: a
• Transition (or system dynamics): p
• Reward: r = rθ (st, at)
• Observation: o
• Police: π
• Rollout: sequentially execute π(s) on an initial state
MPD
• A tuple (s, a, p, r)
Markov property
• No dependency on history or throw away history at
current time point.

Inverse RL
IRL
• Goal: Learn a reward function assuming the experts
are optimal
Compared to BC and RL
Expert
Trajectories Learnt PolicyBehavior Cloning
Reward
Function Learnt PolicyRL
Reward
Function
Expert
TrajectoriesIRL

Inverse RL: Rewards
Rewards Learning
• Reward is ambiguous
• Reward is hard to handcraft
Assume reward is a function of features
• r = ωTφ s assuming linear combination
• φ s is the extracted feature, given state s

Max Entropy IRL
Goal:
• Find the distribution over the observations (expert
trajectories) that matches empirical feature counts in
expectation, and maximizes entropy

Max Entropy IRL
Max Entropy IRL Computation
https://nbviewer.org/github/qzed/irl-maxent/blob/master/notebooks/maxent.ipynb
Stanford Principles of Robot Autonomy II lecture 12

Max Entropy IRL
Max Entropy IRL procedure
• Initialize reward function rθ (rθ = ωTφ s ) and
expert trajectories D
• Solve for the optimal policy πrθ i with respect to rθ.
(train policy with reward function)
• Solve for state visitation frequence Pr(s)
• Compute gradient
• update rθ

Inverse RL
Inverse RL Goal:
• Learn a reward function, assuming the experts are
optimal
Inverse RL (with policy learning) at high-level:
• Expert demonstrations D0 = {τ1, ... , τm}
• Repeat
• Learn reward function rθ(st, at)
• Learn policy given reward function
• Compare learnt policy with expert policy
Update Rewards
Train Policy (RL)Compare with expert

Summary
BC, Interactive IL, Inverse RL

Summary
BC, Interactive IL, Inverse RL

5.6. Others

Others
IL with sequence information
• Use history
• Predict a future horizon
IL with generative model
• GAN
• VAE
• Diffusion model

IL with Sequence Information
Historical information matters
• E.g. autonomous driving
Historical information are used for motion prediction
and ML planning in autonomous driving
• E.g. CCIL: IL for urban driving
• Use history (with training mask) to predict future
trajectory
• Use optimal control to improve trajectory at evaluation
time
CCIL: Context-conditioned imitation learning for urban driving

IL with Sequence Information
Trajectory transformer
• Offline RL using transformer to encode and decode
sequence information
Decision transformer
• Offline RL
Offline Reinforcement Learning as One Big Sequence Modeling Problem
Decision Transformer: Reinforcement Learning via Sequence Modeling

Generative Model for IL
Generative model
• Learning (joint) distribution that matches data
• Sampling: generate data from learnt distribution
Method
• GAN
• GAIL
• VAE
• Used in previous lecture, for grasp generation
• Diffusion model

GAIL: Generative Adversarial IL
GAN
• Generator and discriminator
• Adversarial and equilibrium

GAIL: Generative Adversarial IL
GAIL Procedure
• Sample trajectory from trained model
• Update discriminator, which aims to classify expert
and trained model
• Train student policy which aims to minimize the
discriminator’s accuracy

VAE
Architecture
• Encoder
• Latent vector (distribution)
• Decoder
Sampling
• Sampling z from learnt distribution, and then use
decoder to generate x′
CVAE
• Conditional VAE
• Add conditional input to encoder and decoder

ACT: VAE + Transformer + IL

ACT: VAE + Transformer + IL
https://github.com/tonyzhaozh/act/blob/main/detr/models/detr_vae.py

ACT: VAE + Transformer + IL

Diffusion Model + IL
Diffusion model
• Forward process: add noise
• Backward process: denoise
• Usually use gaussian noise and use network to
reconstruct denoise process

Diffusion Policy: Diffusion Model + IL
Diffusion Policy
Diffusion Policy: Visuomotor Policy Learning via Action Diffusion

Diffusor: Diffusion Model + IL
Planning with Diffusion for Flexible Behavior Synthesis

26
感谢聆听
Thanks for Listening

<!-- course-full-migration:phyai:34-深蓝-机器人抓取与操作-0fe0975a -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 34-深蓝-机器人抓取与操作 · L6-5inverse and offline RL

第六章
Reinforcement Learning

6.5. Inverse and Offline RL

Recap: Inverse RL
pIRL
• Given: expert demonstration data,
• Goal: learn a reward function assuming the experts are
optimal
pCompared to BC and RL
Expert
Trajectories Learnt PolicyBehavior Cloning
Reward
Function Learnt PolicyRL
Reward
Function
Expert
TrajectoriesIRL

Recap: Inverse RL
pIRL
• Given: expert demonstration data,
• Goal: learn a reward function assuming the experts are
optimal
Direct Policy
Learning
Reward
Learning
Access to
Environment
Interactive
Demonstrator
Expert
Trajectory
Behavioral
Cloning
Y N N N Y
Interactive IL Y N Y Y Optional
IRL N Y Y N Y
RL Y N Y N N

Recap: Formulation
pIRL with Linear Rewards
• Rewards (value function) is linear with features
• Features are non-linear mapping of state
• Common assumption in IRL
• � (or �): is the linear weights
• � �  : is the extracted features
� � = ��� �
�� � = ��
�
��� �� |�0 = � = ��
�
���� ��  = � ∙ ��
�
��� ��
The expected return Weights * The expected feature

IRL LP-IRL
pLinear Programming IRL
• Maximize the difference between the expert policy �∗
and other policies ��
• Other policies could come from handcrafted policy, RL
policy, etc.
• Can efficiently compute �� by linearly mixing the
expected features �� �  for both expert and other
policies
• Could be iterative
• Solve reward function �, train new �� (e.g. RL), solve
new reward function �′

Recap: Max Entropy IRL
https://nbviewer.org/github/qzed/irl-maxent/blob/master/notebooks/maxent.ipynb
Stanford Principles of Robot Autonomy II lecture 12
pMax Entropy IRL procedure
• Initialize reward function ��  �� = ��� �   and
expert trajectories D
• Solve for the optimal policy ��� �  with respect to ��.
(train policy with reward function)
• Solve for state visitation frequence �� �
• Compute gradient
• update ��

Offline RL
pRL
• On-policy RL:
• Requires to evaluate and update the policy with
trajectories from current policy
• Examples: VPG, A2C
• Off-policy RL:
• Could use trajectories from “other” policy
• Examples: DQN, DDPG
pOffline RL
• Pre-collected trajectory
• No interaction with environment
• Data driven RL, a “supervised learning” RL approach

Offline RL
pOffline RL
• Imitation Learning (BC) +
• Reward
• Non-expert trajectory
• RL -
• Interaction with environment
pDataset
• Format: (s, a, [s’], r)
• D4RL (Minari)
• BridgeData (robotics data)
pImitation Learning
• Offline RL data can be used for imitation learning
https://github.com/Farama-Foundation/Minari
https://rail-berkeley.github.io/bridgedata/

Offline RL: TD3+BC
pTD3 (Twin Delayed Deep Deterministic Policy
Gradient)
• Variant of DDPG (similar procedure as DDPG)
• Clipped Double-Q Learning: Use two Q-network for
DDPG, to reduce the over estimation in Q learning
• “Delayed” Policy Updates: policy update less frequent
than Q
• TD3 adds noise to the target action
pTD3 + BC
• Offline learning version of TD3
• Add a weight term and BC loss to policy training
• Q-learning stays the same
A Minimalist Approach to Offline Reinforcement Learning 2021

Offline RL: TD3+BC
pTD3 + BC
• Offline learning version of TD3
• Regularization term
A Minimalist Approach to Offline Reinforcement Learning 2021
https://github.com/sfujim/TD3_BC/blob/main/TD3_BC.py
https://github.com/sfujim/TD3/blob/master/TD3.py

Offline RL: CQL
pConservative Q Learning
• Use a CQL loss by conservatively estimate Q value in
“unseen” actions
• Similar to Q-learning (discrete) and DDPG (continues)
procedure

Offline RL: CQL
pCQL loss

Offline RL: Trajectory Transformer and Decision Transformer
pOffline RL with Sequence Modeling
• Trajectory transformer
• Offline RL using transformer to encode and decode
sequence information
• Decision transformer
• Offline RL
• Discussed in previous chapter
Offline Reinforcement Learning as One Big Sequence Modeling Problem
Decision Transformer: Reinforcement Learning via Sequence Modeling

Robotic Applications
pTask
• TriFinger manipulation platform, 3 arms with 3 DoF
each
pObservation
• Robot joint position, velocity, and finger force
• Camera image keypoints, (and optional original image)
pAction
• Robot control command, 50 Hz
pReward
• Kernel distance, e.g. for pushing, this is the distance
to the target position.
pOthers
• Simulation and real-world data available
Benchmarking Offline Reinforcement Learning on Real-Robot Hardware 2023

Robotic Applications
pTask
• Multiple robotic manipulation tasks
pObservation
• Images and robot states from real-world data
• WidowX robot
pAction
• Robot control command
pOthers
• Offline RL pre-training with robot data
• few-shot fine tuning
• Dataset: bridgedata
Pre-Training for Robots: How Offline RL Enables Learning New Tasks. RSS 2023

Robotic Applications
pTask
• Multiple robotic manipulation tasks
pObservation
• Images and robot status
pAction
• Robot control command
pOthers
• Two-stage pre-training
• Pre-training stage 1 with internet videos
• Pre-training stage 2 with robot data
• few-shot fine tuning
• pre-train stage 1 by learning an intent-conditioned
value function (ICVF).
Robotic Offline RL from Internet Videos. ICRA 2024

6.6. Others

Others
pOther Algorithms
• SAC
• PPO
pModel-Based RL
pDiscussions

SAC
pSoft Actor Critic
• Follows DDPG procedure
• Add entropy term in the Value function
• Policy is still argmax
• Use two Q network

PPO
pTRPO
• Policy optimization in a trusted region
• Change the policy update step to an argmax (an
optimization usually through a gradient ascent)
• Constrained optimization and trust-region defined by
KL divergence
• Slightly off-policy, using importance sampling
pPPO
• Convert the KL divergence constrained with a clip
• Surrogated loss

PPO
pImplementation Example
• Stable baseline 3 implementation
• Entropy and GAE are used
https://github.com/DLR-RM/stable-baselines3/blob/master/stable_baselines3/ppo/ppo.py

Model-Based RL
pModel-Based Planning and Control
• MPC: Model Predictive Control
• Compute an optimal trajectory, by minimizing error
with the reference, using a system model
• Formulate a quadratic problem with constraints.
• Refer to Ch.2
• Others: LQR(Linear Quadratic Regulator)
pModel-based RL
• MCTS
• Others

Summary
pModel-Free RL
• Value based method:
• Q learning: 1-step transition to estimate Q by
bootstrapping, implicit argmax policy
• Policy based method:
• VPG: estimate policy gradient with a policy net
• Actor critic method
• Estimate value (advantage) using a value net rather than
Monte-Carlo
pModel-Based RL
pOffline RL
• RL without environment interaction, or IL with
reward function
pInverse RL
• Learn the reward

Summary

Discussions
pRL workflow is hard for real-world application
• Simulation, distributed computing, balance CPU-GPU
usage on servers
• For robotics application, sim-to-real is challenging
pDebugging RL is challenging
• Many approximations are used in RL algorithms
• RL is usually used in a close-loop (control or planning,
rather than prediction), evaluation is challenging
• Hyper-Parameter tuning is difficult
pUse imitation learning as baseline
• IL to pre-train, or use IL data with off-policy methods
pEngineering work required for simulation
• Choose a good simulator
pRL may help to scale up “without” data collection
• The rollout process is a data collection process.

Discussion
pConsider to use some existing RL library to start

28
感谢聆听
Thanks for Listening
!

<!-- course-full-migration:phyai:34-深蓝-机器人抓取与操作-188cb963 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 34-深蓝-机器人抓取与操作 · L7 sec1 Transformers and Generative Model(1)

第七&八章
VLA and VLM&LLM for Robot Learning

p 以机器人抓取为例
2
课程大纲
经典方法
Ch2,3
• 目标位姿估计
• 抓取位姿计算
• 路径规划
• IK解算和关节空间轨
迹生成
监督学习方法
Ch4, 5
• 抓取姿态学习
• 路径规划
• IK解算和关节空间轨
迹生成
* 监督学习也可学习policy或者端到端
强化学习方法
ch6
• Policy学习
• IK解算和关节空间轨
迹生成(可选)
基于大模型的方法
Ch7,8,9
• VLA模型,支持语言
交互和泛化性
• 分层模型方法

Outline
p1. Introduction
p2. Transformers and Generative Model
p3. ACT & Variants, Diffusion Policy
p4. VLM&LLM for Planning
p5. VLA: RT1, RT2, Octo and OpenVLA
p6. VLA: RDT, Pi0 and Others
p7. Dataset and Benchmark
p8. Others & Summary

1. Introduction

Introduction
pComplex task challenges
• Long horizon
• Context dependent
• Fine manipulation
• Possible failure and re-work

VLA and VLM&LLM + visuomotor policy
pRobot Learning
• For grasping
• For Manipulation
• For long-horizon tasks
• Sub tasks (high level planning)
• Manipulation and grasping
pVLA
• End-to-end framework
pVLM&LLM + visuomotor policy
• Hierarchical framework

p End-to-End VLA for robotics
• Static environment
• Various and long-horizon tasks
• Language to spatial actions (6DoF)
• Interaction (language interaction to clarify) with human
p End-to-End Autonomous Driving
• BEV vision (or fusion) representation and multi-task
learning (detection, tracking, mapping, prediction,
planning and etc.)
• Output the planned trajectory
• Task is clear (from A to B)
• Dynamic and various environment, interaction with traffic
participant
• Eventually a 2D space
7
Vision-Language-Action

VLM/LLM + Visuomotor Policy
pVLM/LLM
• High level planner to decompose the tasks (from
human instruction)
pVisuomotor Policy
• Low-level manipulation skills
• One model could be used for several manipulation
tasks
• There could be several models
pController
• Trajectory optimization, filtering, force control
Figure 01 demo, Source: Figure
ACT Model, Source: Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware
(ALOHA)

2. Transformers and Generative Model

Transformers
pScale Dot-Product
pMulti-Head Attention
pEncoder and Decoder

Transformer
pMulti-Head Attention
https://jalammar.github.io/illustrated-transformer/

Transformer Implementation
pMulti-Head Attention
https://pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html
https://github.com/pytorch/pytorch/blob/v2.5.0/torch/nn/modules/activation.py#L973

Transformer Implementation
pEncoder

Transformer Implementation
pDecoder

Transformer Implementation
pAll

Transformer
pTransformer Arch
• Encoder-decoder
• Encoder-only
• Decoder-only
pModel Inference
• Auto-regressive for decoder-only

Transformer Variant
A Survey of Transformers

Generative Model
pVariational Auto Encoder
• An encoder to learn the latent distribution
• A decoder to reconstruct the original input
• Similar to Auto Encoder, but used differently
pDiffusion Model
• Could be treated as a special VAE
• Add noise process to generate the distribution
• Model is used to predict the noise (remove noise) and
reconstruct the original input

VAE
pArchitecture
• Encoder
• Latent vector (distribution)
• Decoder
pSampling
• Sampling z from learnt distribution, and then use
decoder to generate �′
pCVAE
• Conditional VAE
• Add conditional input to encoder and decoder

Diffusion Model
pDiffusion model
• Forward process: add noise
• Backward process: denoise
• Usually use gaussian noise and use network to
reconstruct denoise process

DDPM Implementation
pComponent: DDPM (Denoising Diffusion
Probabilistic Models)
• Forward: add noise
• Backward: denoise
pComponent: Neural Network
• Predict the noise based on the noisy image and step t

Training a Diffusion Model
pTraining
• Only use DDPM forward step
• Add noise and predict the noise (using noisy image
and time step t)
• MSE Loss

DDPM Implementation
pComponent 1: DDPM
• Forward: add noise
• Backward: denoise
pComponent 2: Neural Network
• Predict the noise based on the noisy image and step t

<!-- course-full-migration:phyai:34-深蓝-机器人抓取与操作-b6dcc471 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 34-深蓝-机器人抓取与操作 · 机器人抓取与操作介绍

第一章
机器人抓取与操作介绍

2
介绍
p 机器人的常见形态
p “臂”的形态
p “手”的形态
p 视觉,力和触觉

3
介绍
p “臂”的形态
• 6轴,7轴机械臂
• 其它常见工业用机械臂:Delta,SCARA
p “手”的形态
• 夹爪和灵巧手
• 其它工具末端

4
p 协作“臂”
• 6轴:
• UR构型
• 7轴Franka构型去掉轴3
• 7轴Franka构型
• 超轻量臂Kinova
• 约900mm reach
• 自重8kg左右,负重2-4kg
介绍

5
常见操作任务
p 操作
• Insertion
• Pushing and sliding
• 其它操作任务
p 抓取
• 两指(平行夹爪)抓取
• 灵巧手抓取

source: MIT Fundamentals of robotic manipulation and grasping
by Alberto Rodriguez
6
source: Stanford AA 274B
课程大纲
p Robotic Manipulation 操作
• Robotic manipulation refers to the ways robots interact with the objects around
them
p Manipulation is hard
• Arm, hand, eyes协作
• 一般manipulation问题 -> 有限的manipulation问题 -> 参数化manipulation问题
• 通用grasping -> 静态grasping
• Grasping是manipulation的子集,仍然很有挑战

p 以机器人抓取为例
7
课程大纲
经典方法
Ch2,3
• 目标位姿估计
• 抓取位姿计算
• 路径规划
• IK解算和关节空间轨
迹生成
监督学习方法
Ch4, 5
• 物体位姿估计
• 抓取姿态学习
• 路径规划
• IK解算和关节空间轨
迹生成
* 监督学习也可学习policy或者端到端
强化学习方法
ch6
• Policy学习
• IK解算和关节空间轨
迹生成(可选)
基于大模型的方法
Ch7,8,9
• VLA模型,支持语言
交互和泛化性
• 分层模型方法

p 落地-产品化:
• 机械臂
ü 工业自动化应用:相对场景比较确定和可控
ü 部分生活场景:任务相对比较清晰,e.g. 咖啡机器人,冰淇淋机器人;
• 移动机器人
ü 清洁机器人
ü 配送机器人(酒店,物流,外卖,餐饮)
p 挑战:
• 通用抓取和操作
• 服务机器人
预研 Demo 小批量交付 规模化交付 商业化
产品化研发
机器人应用的特点:
u Demo相对容易
u 长期稳定高质量服务有挑战
u 需求复杂且产品需求高度多样化
u 产品化挑战,商业化更挑战
u 开放场景Corner case多且不好处理
8
落地和挑战

1.1 机器人运动规划控制方法介绍

对比:
• 感知需求:自动驾驶的场景更复杂,机器人识别精度要求更高;
• 无决策&预测模块,无定位&地图模块;
• 规划器:机器人要求6DoF规划,笛卡尔到关节空间,更有挑战性;
• 控制:机器人要求力控,精细操作要求复杂。
感知 规划 控制
机器人(机械臂)算法主链路
地图 定位 全局路径
传感器 感知 预测 决策规划 控制
自动驾驶算法主链路
仿真 数据 测试 计算单元 驱动 系统&
中间件
基础设施
传感器
运动学
机器人场景众多且分散,是否更加具有挑战需要看具体场景
需求以及量化指标
10
Overview

p Rotation, Translation and Homogenous Transformation
p Frame:
• 可以用 � 来表达位姿关系
• 也是一个坐标系
11
Notation Descriptions
��� 3 × 3 rotation matrix,b坐标系到a坐标系
��� 4 × 4 transformation matrix,b坐标系到a坐标系
� a 3 × 1 vector representing spatial position
��� � transpose of ���
Notation of Rigid Body

p 常见表示
• 旋转矩阵 SO(3):3 ×3 matrix
• 欧拉角:3 ×1 vector,
• 四元数:4 ×1 vector, (x, y, z, w)
• 轴角: 3 ×1 vector(轴)+ scaler (角)
p 欧拉角:
• 3 ×1 vector,多种旋转顺序,roll-pitch-yaw是常见顺序;
有万向锁问题;但是表达比较直观,计算diff也比较容易。
p 四元数:
• 4 ×1 vector, �, �, �, � ;无万向锁问题,编程比较常用;
不太直观。
12
Rotation

p 万向锁
p (pitch 90度时roll和yaw的motion一致)
p RPY顺序,当\beta为90度时,
p 物理上,来自旋转顺序
p 自身旋转和固定坐标系旋转
p 右乘(自身旋转):
p 先绕x轴旋转,再绕y轴旋转,最后绕z轴旋转,那么总的旋
转矩阵为这三个旋转矩阵的乘积(按照旋转的顺序从右到左
相乘): � = ������
p Special Euclidean Group SE(3)
13
Rotation & Transformation

p 正运动学 Forward Kinematics:
• 机器人可以被看作是link和joint(revolute或者prismatic)的组合
• 简单的说:对于给定的机器人,给定关节角度�,计算末端空间笛卡尔空间6DoF位置
p DH参数法
• 对机器人的每个关节做frame assignment
ü Z轴一般是旋转轴,x轴是两个旋转轴的common normal
• 定义相关assignment的规则和约定
• 注意DH的变种,classic DH和modified DH
同一构型和姿态不同的frame assignment
Source:intro to robotics by J Craig
14
DH参数:
�:连杆长度,即坐标轴 ��−1​ 与坐标轴  ��​ 沿着坐标轴  ��  的有向距离。
�:连杆扭角,即坐标轴  ��−1  与坐标轴  ��​ 之间的夹角。
�:关节偏距,即原点  �� 与原点  ��−1​ 沿着坐标轴  ��−1 的有向距离。
�:关节角,即坐标轴  ��−1与坐标轴  �� 之间的夹角。
变换关系 � =
经典方法回顾-运动学

p DH参数案例
p Franka: 使用Craig convention (modifued DH)
15
经典方法回顾-运动学
https://frankaemika.github.io/docs/control_parameters.html

p 李群和李代数基础
p a group that is also a differentiable manifold, such that group
multiplication and taking inverses are both differentiable.
p SO(3) SE(3)都满足李群的性质要求
p 李代数:  SE(3)李群对应的李代数se(3)
p POE(指数积)-正运动学介绍
• 螺旋运动:通过螺旋轴和转角表达
• T的计算
• 机器人正运动学可以用指数乘法表示
16
经典方法回顾-运动学
Reference: Modern Robotics: Ch3 & Ch4

p Jacobian
• 对于一个具有 n个关节的机器人,其 Jacobian 矩阵 J是一个 6*n 的
矩阵(对于一般的三维空间操作,考虑位置和姿态的六维向量),
其中每一列对应一个关节,矩阵的元素表示末端执行器在基坐标
系下的线速度和角速度与关节速度的关系。
• Measures the relationship of “velocity”
• 可以通过解析法或者数值法求Jacobian
17
� = ���� � ��
经典方法回顾-Differential Kinematics

p 给定笛卡尔空间末端位姿,求解关节角度�
p 6轴机械臂,6个自由度,无解或者有限多组解
p 7轴机械臂,无限解,或者无解
p 数值解法
• Jacobian 求逆和数值迭代
p 运动学奇异性
• 一般来说 J 不可逆
• 一般来说,旋转轴共轴的时候会出现(多个轴只能提供相同的运
动,就意为着运动能力的缺失)
• 在工作空间边缘附件容易出现
18
��×1 = ��� �������
经典方法-逆运动学

p 雅可比矩阵和IK位置求解方法
p 伪代码:
p 注意Jacobian求逆的数值方法
• LM,SVD,QP等
p 注意local minimum的处理方法
• Line search等
https://petercorke.github.io/robotics-toolbox-python/IK/stubs/roboticstoolbox.robot.IK.IK_LM.step.html
IK LM方法求Jacobian逆
19
����� = ����� + �−1����
经典方法-逆运动学

p 规划控制架构
• 任务规划,路径规划,轨迹规划&优化
p 任务规划
• 任务拆解
p 空间:
• 构型空间 Configuration space
• 笛卡尔空间
• C-space到笛卡尔的映射相对容易
p 路径规划-高维空间
• 基于采样的方法: RRT, PRM
• 基于优化的方法
• 后处理
• 碰撞检测
https://github.com/zhm-real/PathPlanning
20
经典方法-规划

p 轨迹生成&规划&优化介绍
p 基于sampling based方法生成的path往往需要后处理平滑
p C-space(joint space)需要做速度规划,往往通过cubic spline
等方法来实现,保证联系且满足一定的边界约束
p 再C-space和Cartesian space的变换,优化和碰撞检测需要处理
给定起点和终点,4个via-point,每个停留1秒,规划joint轨迹
21
经典方法-规划

p 控制系统:
• 建模方法
p 控制算法:
• PID
• MPC
p 控制应用:
• 关节模组控制(不cover)
• 力控
ü 末端力控
ü 关节力控
p 从笛卡尔空间到关节控制
22
经典方法-控制

23
1.2 机器人传感器和视觉介绍

p 视觉:RGB和深度
• 通过RGB完成检测分割等像素任务
• 通过depth计算3D信息
24
p 力传感器:关节和末端
• 关节力传感器测量关节力矩,可以估计末端力
• 末端单轴或多轴传感器直接测量末端力,一般
更加准确可靠
p 编码器:
• 测量关节位置
p 触觉传感器
• 触觉信息
传感器和感知-传感器类型

p 主要任务:目标检测、分割和位姿估计
p 3D空间信息计算
p 相机像素坐标系到相机3D坐标系
p 相机坐标系到机器人末端(base)坐标系
p 根据场景,可以通过不同的方式来构建3D信息
• Voxel (octree),点云,mesh,3DGS
• 用于规划避障和确定目标
25
传感器和感知-视觉感知任务

26
1.3 机器人学习方法介绍

p 通过学习的方法来解决机器人问题,特别是规划和控制问题
p 常见学习任务
• 运动学和规划器:
• 机器人运动学学习:学习机器人FK和IK模型,输出一般为关节角
• 通用规划学习-sampling-based planning:输出一般为采样点
• 任务学习
• 静态场景-抓取:输出一般为抓取位姿
• 操作学习&policy学习(例如叠衣服):输出一般为action
• 通用场景学习(语言指令+长时序任务):输出action,(中间一般有planning)
27
机器人学习方法-介绍

p 常见通用末端
• 二指夹爪:adaptive,parallel
• 三指夹爪
• 灵巧手
p 专用末端
• 吸盘
• 其它process工具
28
机器人学习方法-监督学习方法

p 抓取位姿学习&数据集
• 二指&平行夹爪-Planar抓取:
ü Cornell
ü Jacquard
• 二指&平行夹爪- 6DoF抓取:
ü Graspnet
ü Grasp anything
• 灵巧手抓取:
ü DexYCB
29
机器人学习方法-监督学习方法-抓取任务

p 强化学习一般定义为MDP和POMDP问题,通过 s, t, a, r 来定
义状态转移和奖励函数
p 相比于监督学习,一般不需要数据集,通过探索来得到数据
p 可以通过reward来定义长期奖励,intuitively比较适合规划任务
p 可以通过policy iteration来迭代,上限更高
p 对数据采集要求量大,对仿真要求高,相对不容易训练,且训
练成本较高
p 需要Gym env 和 仿真环境
p 需要处理sim-to-real问题
30
机器人学习方法-强化学习方法-操作任务

p 长时序复杂任务往往比较挑战
• 例如下图的gearbox组装任务,步骤繁多,且有出错的可能;
• 任务可能较为多样化,基于规则的方法相对难以调整,以及难以和
人自然交互
p 两种范式(非定义)
• VLA端到端模型介绍
ü Vision-Language-Action
• VLM&LLM + Control Policy 分层模型
ü Task planner + control action
• 两者之间的界限不严格
A Survey on Vision-Language-Action Models for Embodied AI
31
机器人学习方法-大模型

p 机器人VLA模型-端到端方法
• 静态场景
• 任务多样化,且描述方式多样化
• 语言到动作有gap
• 有一点的交互和澄清的需求
p 自动驾驶-端到端方法
• 通过一个纯视觉(UniAD)或者融合(FusionAD)的BEV模
型来完成端到端的多任务(感知、地图、预测、决策
规划)自动驾驶模型
• 输出是规划轨迹(5秒左右)
• 任务理解容易,e.g. a点到b点;或者根据routing行驶
• 但是场景和行为多样化;决策交互和感知有挑战;动
态场景
32
机器人学习方法-大模型

p 分层规划方案VLM&LLM + Control Policy
• 大模型做任务拆解和规划
• 相关动作模型(control policy, visuomotor policy)输
出轨迹
• 传统算法优化轨迹
33
ACT Model, Source: Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware
(ALOHA)
Figure 01 demo, Source: Figure
机器人学习方法-大模型分层框架

p LLM&VLM for planning
• 通过prompt来做任务规划
• 输入描述和能力,生成伪代码,代码,或者任务序列
• 最上层任务规划和人机交流,低频
34
https://github.com/microsoft/PromptCraft-Robotics/blob/main/examples/manipulation/pick_stack_msft_logo.md
机器人学习方法-大模型

35
1.4 实践工具

自动驾驶产品研发流程
*机器人产品这里更多指自主或生活场景里通用&半通用机器人产品,非经典的机器人自动化产品
自主智能化产品共有挑战:
1. 深度影响环境&安全相关;
2. 测试无法充分覆盖所有使用场景。
机器人产品研发流程
仿真测试
/
模块测试
单元测试
人工测试
/结构化灰度
版本发布
产品&研发
产品需求
设计 需求评审 技术方案设计 &评审
运营
开发
运营问题
反馈&收集
新功能
x周完成功能需求和自测
x周通过测试发版
36
研发流程
仿真测试/
模块测试
单元测试
结构化测试运营/路 测
数据挖掘
&Case回流
研发
编辑场景
Rosbag /
cyberlog场景
问题分析 方案设计 开发
场景集建设
每x周一个tag版本
MR窗口周期
Badcase或
其它挖掘规则

p 机器人中间件:ROS&ROS2
p 可视化工具和插件
p 核心算法和工程包:ROS Control,Navigation,Moveit
p 消息通讯和序列化
p 自动驾驶中间件Cyber
37
机器人实践工具-ROS

p 常用ROS包
• ROS2 Control
ü Control manager -> Controllers
ü Resource Manager -> HW components
• ROS2 Navigation
• Rviz2:可视化
• MoveIt2:motion planning
https://control.ros.org/humble/doc/ros2_control/hardware_interface/doc/writing_new_hardware_component.html
HW 实现接口
38
机器人实践工具-ROS

p 仿真引擎
• V-rep(CoppeliaSim )
• MuJoCo
• Bullet
p 仿真环境
• Isaac Sim
• RLbench
• Gazebo
p 业界使用-仿真测试:
• 模型
• 研发测试
• 发布测试和回归
39
机器人实践工具-仿真

p CoppeliaSim (PyRep)仿真图像和代码
• 代码示例和动画
• RLBench基于PyRep,有相关数据集和标准任务
https://github.com/stepjam/PyRep/blob/master/examples/example_panda_ik.py
40
机器人实践工具-仿真

p Docker:部署和研发标准化方案
• Image and container
• Docker build 构建image
• Docker run 运行container
• Docker exec 进入正在运行的container
41
机器人实践工具-其它

p 调试:logging, GDB&PDB, 性能分析perf, profile
p Git:熟练使用
p 业界研发流程:需求-技术评审-开发-自测-提测
42
p 调试:logging
• Logging是自测和运营问题的重要排查手段,
• 自动化log分析也是生产环境提效的手段
• 好的log习惯很重要
p 调试:GDB&PDB
• GDB用于断点,core dump排查等
• 其它静态分析,单测,内存分析等相关工具也需要有
所了解
p 性能分析perf, profile
• 生产环境中,算法工程师需要和软件,系统积极
配合准备相关的排查链路和需求
p Git
• 有比较好的git使用习惯,commit习惯
• 熟悉常见操作,特别是分支合并操作
• 熟悉团队的MR&PR提交规则https://docs.ros.org/en/humble/Tutorials/Demos/Logging-and-logger-configuration.html
机器人实践工具

https://missing.csail.mit.edu/
43
机器人实践工具
仿真测试
/
模块测试
单元测试
人工测试
/结构化灰度
版本发布
产品&研发
产品需求
设计 需求评审 技术方案设计 &评审
运营
开发
运营问题
反馈&收集
新功能
x周完成功能需求和自测
x周通过测试发版
p 调试:logging, GDB&PDB, 性能分析perf, profile
p Git:熟练使用
p 业界研发流程:需求-技术评审-开发-自测-提测
p 其它知识:
p The Missing Semester of Your CS Education 【MIT】

p 课程大纲和介绍
• 机器人形态,“手”和“臂”
• 机器人操作任务
p 机器人运动学和数学基础
p 规划、控制、感知、学习简介
p 大模型和机器人介绍
• 端到端方法
• 分层方法
p 机器人实践工具
• 研发流程和范式
• ROS、仿真与其它开发工具
44
总结和回顾

• Introduction to robotics 3rd edition, J. Craig
• Modern Robotics:
• Robotic Manipulation, Russ Tedrake
• Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware
• A Survey on Vision-Language-Action Models for Embodied AI
• ChatGPT for Robotics: Design Principles and Model Abilities
45
Reference

46
感谢聆听
Thanks for Listening
!

<!-- course-full-migration:phyai:34-深蓝-机器人抓取与操作-d2948d6d -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 34-深蓝-机器人抓取与操作 · L7&8 sec4 LLM&VLM for planning

4. LLM & VLM for Planning

VLM&LLM for Robotic Planning
Hierarchical Planning
• LLM & VLM for interacting with human
• Use prompt with VLM&LLM to generate output
• Visuomotor policy (or rule-based, hybrid policy) for
executing

VLM&LLM for Planning
VLM&LLM for robot code generation
VLM& LLM for robot sub-task generation
Others
• PDDL generation
• Chain of Thoughts (CoT)
• LLM Planning
• Sub-task and affordance evaluation
VLM & LLM
Language
Vision
Subtasks
Code
COT
Others
VLM&LLM architecture
• Output format and low-level integration
• Code, subtask (language description), etc.
• Prompt rather than training or finetuning
• Complex tasks & human language to robotic actions
• Generalization to scenes and tasks
• Details of low-level policy (and control) are not
discussed most of the time
• E.g., code generation assumes simple primitives for
low-level policy

VLM&LLM for Planning
VLM & LLM
Language
Vision
Subtasks
Code
COT
Others
1. Find apple
2. Pick up
3. Bring it back
def find_obj(apple):
xxx
...
Language
conditioned policy,
or rule-based policy
Low-level pre
defined functions
PDDL, STL Traditional planning
VLA model, second
round actions
I am
Hungry

Microsoft ChatGPT for Robot Series
Control robot through LLM
• Crafted prompt
• Description: scenario, tasks, robots
• Available actions / functions
• Output:
• Python code to combine available actions
• For airsim demo, code will be executed during
the interaction
• Step-by-step output
• For different tasks, such as drones, mobile
navigation, manipulation, etc.
• Iterative interaction (plan generation) with
LLM
• Low level control through scripted action or
module
ChatGPT for Robotics: Design Principles and Model Abilities
Chatgpt empowered long-step robot control in various environments: A case application
GPT-4V(ision) for Robotics: Multimodal Task Planning from Human Demonstration

Microsoft ChatGPT for Robot Series
Example prompt for different robots
• Description, available function, and dialogue
• Output python code format
ChatGPT for Robotics: Design Principles and Model Abilities

Microsoft ChatGPT for Robot Series
Example prompt for different robots
• Description, available function, and dialogue
• Output python code format
ChatGPT for Robotics: Design Principles and Model Abilities

Microsoft LLM for Robot Series
Long horizon task with LLM
• Structured input and output for robotic tasks (high-
level task planning)
• Low-level planning through demonstration
• A workflow to generate whole planning
Chatgpt empowered long-step robot control in various environments: A case application
https://github.com/microsoft/ChatGPT-Robot-Manipulation-Prompts/tree/main

Microsoft LLM for Robot Series
Long horizon task with LLM
• Define a structure for LLM prompt and response
• Input:
• Environment: assets (states) and objects (states)
• instructions
• Output:
• task cohesion (sequence, instruction, object)
• Summary, environment before and after
Chatgpt empowered long-step robot control in various environments: A case application
https://github.com/microsoft/ChatGPT-Robot-Manipulation-Prompts/tree/main
https://github.com/microsoft/ChatGPT-Robot-Manipulation-Prompts/blob/main/examples/task_decomposition_dual_arm/prompt/prompt_example.txt

Microsoft ChatGPT for Robot Series – GPT4V
Two-step approach with video input
• Ground subtasks from human demonstration
• Hierarchical task planning
• One-shot learning
GPT-4V(ision) for Robotics: Multimodal Task Planning from Human Demonstration
https://github.com/microsoft/GPT4Vision-Robot-Manipulation-Prompts

Microsoft ChatGPT for Robot Series – GPT4V
Two-step approach with video input
• Ground subtasks from human demonstration
• Prompt with required output format (similar format to
previous slides)
• Task generation
• Symbolic task plan from VLM&LLM
• Low-level planner from affordance analyzer, focus on
human hands and objects
• Such as grasp, movehand, rotate, and etc. those can be
used as low-level policy
GPT-4V(ision) for Robotics: Multimodal Task Planning from Human Demonstration

VLM & LLM for Robotic Planning
Improvement over previous high-level planning

SayCan
Generalist robots with hierarchical planning

SayCan
General robots with Hierarchical model
High-level: LLM for task planning
• 540B PaLM model, and 8B, 64B model
• 137B parameter FLAN model
Low-level: control policy and value function with
language description

SayCan
LLM to generate subtasks
• For example:
• User instruction: "I just worked out, can you bring me a
drink and a snack?"
• The language model decomposes it into: "1. Find a
drink; 2. Pick up the drink; 3. Bring it to me; 4. Find a
snack; 5. Pick up the snack; 6. Bring it to me; 7. Done."
Low-Level: value function and policy
• Affordance here as the probability of successfully
execute the subtasks
• Low level uses language conditioned policy
• IL: BC-Z
• RL: MT-OPT
• Value (affordance) function trained with low-level
policy. 1.0 for success episode; 0 for failure episode
Others:
• Adding skills
• Train skills in BC/RL and value function; add skills and
update the prompt;
• Integrating CoT (Chain of Thoughts)

Code as Policy
Code Generation with LLM
https://colab.research.google.com/drive/124TE4TsGYyrvduzeDclufyvwcc2qbbrE
https://code-as-policies.github.io/

Code as Policy
Prompt Examples
https://colab.research.google.com/drive/124TE4TsGYyrvduzeDclufyvwcc2qbbrE#scrollTo=XOqyIcuzoT3I

LLM for Robotics: Code as Policy
LLM for robotics:
• Code and logic generation
• LMP (Language Model Programming)
• For robotic code generation LMP performs better
• Hierarchical code generation
Prompt
• Hints
• Examples
Code as Policies: Language Model Programs for Embodied Control

Chain of Thoughts
CoT (Chain of Thoughts)
• Improve the LLM with CoT prompt
• CoT can be used in finetuning, or directly
used in inference
Next token prediction for LLM is difficult
• For applications such as math
• Similarly , for robotic tasks, next token
prediction for a simple instruction could be
difficult
Chain-of-Thought Prompting Elicits Reasoning in Large Language Models
Generate Subgoal Images before Act: Unlocking the Chain-of-Thought Reasoning in Diffusion Model for Robot Manipulation with Multimodal Prompts

Robotic Planning with CoT
Use CoT to improve prompt
• Use Embodied CoT with OpenVLA
• Use language to reason the tasks and motion
Robotic Control via Embodied Chain-of-Thought Reasoning

Others: LLM as Translator and Checker
LLM for NL to STL
• Translate natural language (NL) to Signal Temporal
Logic (STL)
• Signal Temporal Logic (STL) is a formal language used
to specify and reason about the behavior of continuous
signals over time
AutoTAMP: Autoregressive Task and Motion Planning with LLMs as Translators and Checkers

Others: LLM for PDDL
PDDL (Planning Domain Description Language):
• A robotic task planning description language
• A traditional method for task planning
LLM+P: Empowering Large Language Models with Optimal Planning Proficiency
Generalized Planning in PDDL Domains with Pretrained Large Language Models

Others: PaLM-E
Model
• 562B multimodal language model
• Output action description, assume that there exists a
low-level policy or planner that can translate these
decisions into low-level actions
• Able to handle multiple input modalities, as well as
generalizing to various tasks (at high-level planning)

Summary
VLM & LLM for robotic planning
• As high-level task planner
• Interacting with human & natural language
• Output different format for lower-level tasks
• SayCan framework covers high-level and low-level
• Others:
• LLM for navigation*
VLM & LLM
Language
Vision
Subtasks
Code
COT
Others
Visuomotor policy
Rule-based policy
Hybrid policy
Language
conditioned policy
VLA policy
Representation for lower level
Low-level Policy
• Language conditioned policy
• Selected policy
• Visuomotor, rule-based, hybrid policy
• High-quality completion of a “limited-set” of low-
level tasks is important, probably more important than
generalize to “unlimited-set” of tasks
Controller
*Advances in Embodied Navigation Using Large Language Models: A Survey

<!-- course-full-migration:phyai:34-深蓝-机器人抓取与操作-5f964004 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 34-深蓝-机器人抓取与操作 · L7 sec6 VLA：RDT, Pi0 and Others

6. VLA: RDT, Pi0 and Others

VLA: Vision-Language-Action Model
Visuomotor Policy + VLM&LLM Planning ≈ VLA
Robot
Actions
Scenarios and tasks
VLA approach: VLM + Actions
VLM/LLM + policy approach
Language conditioned policy usually
not able to complex tasks such as
clean the room

RDT
Robot Diffusion Transformer

RDT Example Tasks

RDT - Model
Model size
• 1.2B base, 170M small
Vision
• SigLIP (pre-trained)
Language
• T5-XXL (pre-trained)
Action
• Diffusion policy head
Transformer
• DiT
Action Chunking
• 64 actions chunk size
History
• Use 2 image history
Problem Formulation
• Formally, given a language instruction l, the policy
is presented with an observation o at time t ∈ N+;
and then it produces an action at to control the two
robot arms to achieve the goal specified by l.

RDT - Model

RDT – Unified Action Space
Unified Action Space encoding
• Pad 0s if data unavailable
Unified Action Space

RDT- Training and Data
Pretraining
• 48 H100 for 1 month, with 1M+ trajectories,
• 1M+ robotic trajectories, uses Tfrecords, adopted
from open-X;
• Not trained on VLM dataset
Finetune
• 6K trajectories from mobile aloha
• three days to fine-tune this model using the same
GPUs for 130K steps
Inference with 4090
• action chunk inference frequency of 6 Hz (action
chunks per second) and
• an average action inference frequency of 381 Hz
(actions per second)

RDT - Evaluation
Experiments
• Unseen tasks, scene and instruction following
Real-world
• Dual arm mobile platform similar to mobile aloha

RDT - Code
RDT Block

RDT - Code
RDT

RDT - Code
Inference

RDT - Code
Inference

PI0

PI0 – Example Tasks

PI0 - Model
Model size
• 2.6B base model, using pretrained VLM
• 470M small model, non-VLM
Vision
• ViT + SigLIP (pre-trained, in PaliGemma)
Language
• Gemma’s SentencePiece tokenizer
Action
• Action expert and flow match
• D=18, to accommodate two 6-DoF arms, 2 grippers, a
mobile base, and a vertically actuated torso
• Action chunk of 50 step horizon
Transformer
• PaliGemma (Gemma 2.6B + SigLIP 400M)
• MOE and Block-wise causal attention mask
Problem Formulation
• Use LLM/VLM training paradigm for VLA
• Train a VLA from pretrained VLM
https://huggingface.co/blog/zh/paligemma

PI0 - Model
MOE
• Block-wise causal masking is used such that VLM
block attends to itself, proprioception (sharing
weights with action) attends to itself and VLM
https://github.com/allenzren/open-pi-zero

PI0 – Training and Data
VLM Pretraining
• Using pretrained VLM model Gemma 2.6B
PI0 Pretraining
• 9.1% open dataset including Open-X modified, etc.
• 903M timesteps of data from private datasets
• 106M steps are from single-arm robots
• 797M are from dual-arm robots
• If 10Hz, about 25k hours data
• Actually 10k+ hour data
Finetuning (post training)
• Different tasks require very different datasets,
• 5 hours data for simplest task
• 100 or more hours of data for most complex tasks
Inference
• For the 20Hz UR5e and Franka robots: run inference
every 0.8 seconds (after executing 16 actions),
• For all other robots, which run at 50Hz: run inference
every 0.5 seconds (after executing 25 actions).

PI0 - Evaluation
Evaluation on 7 different robot
• Compared with openvla and octo
• Finetuning comparing with openvla, octo, ACT and
DP

PI0 Evaluation
Ablation
• on small size model and instructions

PI0 – Open Source
Open source
• Official jax
• Non-official pytorch
https://github.com/Physical-Intelligence/openpi
https://github.com/allenzren/open-pi-zero

PI0 – Model Code
Official
• Jax, flax.finen and flax.nnx

PI0 – Model Code

Summary
PI0 and RDT and OpenVLA
• Token – transformer – decoder
• Tokens (vision, text, low-dimension input)
Model size Action Pretraining Backbone
PI0 2.6B + Flow-match VLM; Open-X PilaGemma
RDT 1.2B Diffusion Open-X DiT
OpenVLA 7B + One-step VLM; Open-X Llama

Summary of VLA
Interleaved method deal with sequence in VLM, while policy head deal with sequence in itself
Towards Generalist Robot Policies: What Matters in Building Vision-Language-Action Models

Summary of VLA
Findings in VLA Design
Towards Generalist Robot Policies: What Matters in Building Vision-Language-Action Models

<!-- course-full-migration:phyai:34-深蓝-机器人抓取与操作-a51866e9 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 34-深蓝-机器人抓取与操作 · Dataset

7. Dataset

Minari and D4RL
pD4RL
• Dataset for Reinforcement Learning
• Later become part of Minari
pMinari
• RL dataset, can be used for imitation learning
• Format and interface
• Mainly gym (gymnasium, gymnasium_robotics) and
mujoco data
• Episodic and step data
obs
actions
rewards
others
Episode 1 Episode 2 Episode N

Minari and D4RL
pSample code
obs
actions
rewards
others
Episode 1 Episode 2 Episode N

Minari and D4RL
pSample code
• Load data with pytorch
obs
actions
rewards
others
Episode 1 Episode 2 Episode N

OXE: Open-X Embodiment Dataset
pexamples
https://docs.google.com/spreadsheets/d/1rPBD77tk60AEIGZrGSODwyyzs5FgCU9Uz3h-3_t2A9g/edit#gid=0

OXE: Open-X Embodiment Dataset
pRLDS format
• https://github.com/google-research/rlds#dataset-
format
• Slightly different from Minari, RLDS organize data
with steps
https://colab.research.google.com/github/google-deepmind/open_x_embodiment/blob/main/colabs/Open_X_Embodiment_Datasets.ipynb
obs
actions
rewards
others
Episode 1 Episode 2 Episode N

OXE: Open-X Embodiment Dataset
pHuggingface Datasets
• Loading through huggingface datasets interface
https://github.com/octo-models/octo/blob/main/examples/06_pytorch_oxe_dataloader.py

OXE: Open-X Embodiment Dataset

Other Dataset
pCALVIN
• Language conditioned policy dataset
• Come with environment
pRoboMimic
• Sim and real robot manipulation data
pOthers
https://github.com/mees/calvin/tree/main/dataset
https://robomimic.github.io/docs/datasets/overview.html

Sim to Real
pSim to Real
• When training or evaluation with simulation data
• Simulation and reality data distribution difference
• Perception gap
• Physics gap (robotic manipulation)
• Behavior gap (autonomous driving)
• Domain randomization and adaptation
Sim-to-Real Transfer in Deep Reinforcement Learning for Robotics: a Survey
https://lilianweng.github.io/posts/2019-05-05-domain-randomization/

Evaluation
pMujoco simulator
• Mujoco is a physics engine
• Also come with rendering and simulation
• Can integrate with OpenAI gym interface
• ACT & ALOHA uses mujoco to setup tasks, and
computer the success rate

Evaluation
pManiSkills2&3
• Unified Benchmark for Generic and Generalizable
Manipulation skills, with simulation, data and
benchmark tasks
• ManiSkill2 includes 20 manipulation task families with
2000+ object models and 4M+ demonstration frames
• Based on SAPIEN simulator
• Gym-interface for learning workflows
• GPU acceleration for vectorized env (Maniskills3)
• Soft-body support

Evaluation
pSimplerEnv
• Simulation for VLA
• Try to match the simulation and real-world
performance
• Based on SAPIEN simulator
• Real-to-sim evaluation
• Goole robot and bridgedata setup
• Simple interface

Evaluation
pLIBERO
• Environment and teleoperation dataset
• Life-long learning
• Desing of tasks
• built on top of Robosuite (which is based on Mujoco)

Evaluation
pGazebo simulator
• Easy integration with ROS
• More suitable for verification before deployment to
real robot
• Not used much in robot learning community

Evaluation
pV-Rep simulator and RLBench
• V-Rep (coppliasim) simulator
• PyRep interface and RLBench environment
• Used by some of robot learning research (e.g. peract,
RVT and etc.)
pNvidia Isaac
• Sim/Lab/Gym
• Nvidia simulation
pRoboSuite
• Based on mujoco

Evaluation
pReal world robot
• pi0 uses seven different robots;
• RDT1B uses a mobile dual-arm robot;
• RT1&2 mainly uses google robots
• Octo uses WidowX, UR, Franka, Aloha, etc

8. Summary

General Robotic Learning
pRobot learning challenges: complex and general
tasks, example of assembly
• Long horizon
• Context dependent
• Fine and contact-rich manipulation
• Possible failure and re-work
Visuomotor Policy + VLM&LLM Planning ≈ VLA
Robot
Actions
Scenarios and tasks
VLA approach: VLM + Actions
VLM/LLM + policy approach
Language conditioned policy
usually not able to complex tasks
such as clean the room
pApproaches
• VLA
• End-to-end framework
• VLM&LLM + visuomotor policy
• Hierarchical framework
• High-level planning
• Low-level instruction-based policy

Key Components
pTransformers and Generative models

VLM/LLM Planning + Visuomotor Policy
pVLM/LLM
• High level planner to decompose the tasks (from
human instruction)
pVisuomotor Policy
• Low-level manipulation skills (with instructions)
• One model could be used for several manipulation
tasks
• There could be several models
pController
• Trajectory optimization, filtering, force control
VLM & LLM
Language
Vision
Subtasks
Code
COT
Others
Visuomotor
policy
Rule-based
policy
Hybrid policy
Language
conditioned
policy
VLA policy
Representation for lower level

VLM/LLM Planning + Visuomotor Policy
LLM Planning as code generator
LLM Planning as sub-tasks planner
ACT: VAE based visuomotor policy
(3D) Diffusion Policy

p End-to-End VLA for robotics
• Static environment
• Various and long-horizon tasks
• Language to spatial actions (6DoF)
• Interaction (language interaction to clarify) with human
p End-to-End Autonomous Driving
• BEV vision (or fusion) representation and multi-task
learning (detection, tracking, mapping, prediction,
planning and etc.)
• Output the planned trajectory
• Task is clear (from A to B)
• Dynamic and various environment, interaction with traffic
participant
• 2D space motion
23
Vision-Language-Action

p End-to-End VLA for robotics
• Tokenization of vision, language and states (sensors)
• Transformers or pre-trained VLM
• Action decoding from output tokens
Vision-Language-Action

Figure Helix

26
感谢聆听
Thanks for Listening
!

<!-- course-full-migration:phyai:34-深蓝-机器人抓取与操作-b7d3b8f3 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 34-深蓝-机器人抓取与操作 · L7 sec5 VLA：RT系列、Octo与OpenVLA

5. VLA: RT1, RT2, Octo and OpenVLA

VLA: Vision-Language-Action Model
Visuomotor Policy + VLM&LLM Planning ≈ VLA
Robot
Actions
Scenarios and tasks
VLA approach: VLM + Actions
VLM/LLM + policy approach
Language conditioned policy usually
not able to complex tasks such as
clean the room

VLA: Vision-Language-Action Model
Visuomotor policy
• For 1 or a few tasks (skills)
• Could work with language (with modifications)
• Not able to reason complex instructions
• Focus on skill-level learning, generalize to same task
(or similar task) with different scenarios
• Examples:
• ACT, Diffusion Policy, Behavior transformer and their
variants
• Training with hundred level of data
VLA
• For general purpose robotic tasks, usually many tasks
• Work with language
• Able to reason complex instructions,
• Able to generalize to: New tasks; New scenarios; New
robots
• Examples:
• RT1, RT2, Octo, OpenVLA, RDT, Pi0, GR2, and etc
• Very large size data pre-training, and optional
finetuning
Visuomotor Policy + VLM&LLM Planning ≈ VLA

Background
LLM & VLM
• Transformers and tokenization
• LLM: GPT-2 implementation *
Flamingo
Multimodal Few-Shot Learning with Frozen Language Models
Benchmark Evaluations, Applications, and Challenges of Large Vision Language Models: A Survey
* https://www.youtube.com/watch?v=l8pRSuU81PU

Background
Language conditioned policy
• Fusion of vision and language features
VLA
• Pretrained VLM + finetuning with robot data
• Simplified VLM structure and trained with robot data
Others
• Robotics people usually use VLMs rather designing
them

Introduction
VLM + Actions
Towards Generalist Robot Policies: What Matters in Building Vision-Language-Action Models

RT-1
RT-1
• Robot Transformer 1
• Small size model
• More like a language conditioned policy, rather than a
VLA

RT-1
Vision Encoder
• EfficientNet-B3 (pre-trained) to tokenize images
Language Encoder
• Universal Sentence Encoder
FiLM for Vision-Language Fusion
• FiLM (Feature-wise Linear Modulation)
• FiLM(x, z)
Token Learner
• an elementwise attention module that learns to map a
large number of tokens into a much smaller number of
tokens (91 to 8 tokens)
Action output
• each action dimension in RT-1 is discretized into 256
bins
• 11 dimension: mode; arm (x, y, z, r, p, y, gripper),
base (x, y, yaw)

RT-1
Training
• trained fully with 30k tele-operation demonstrations
over 13 robots and 744 tasks.
• Tasks such as pick-and-place, move obj, open obj and
etc.
• Not many complex manipulation tasks (as compared to
ACT and DP)
• Loss
• Cross Entropy for discrete actions
Long-Horizon task with SayCan

RT-1
Others
• Causal Attention
• FiLM within EfficientNet
• Generalization to unseen scenarios and tasks
• RT1 is about 35M parameters, Eventually an imitation
learning with language condition (not really a VLA
model), could work with PaLM-E, SayCan
• Implementation:
• Unofficial pytorch implementation *
• Official jax and flax.linen implementation #
*https://github.com/lucidrains/robotic-transformer-pytorch/blob/main/robotic_transformer_pytorch/robotic_transformer_pytorch.py
#https://github.com/google-deepmind/open_x_embodiment/blob/main/models/rt1.py

RT-1 Sample Code

RT-1 Sample Code

RT-1 Sample Code

RT-2
Early work on integrate action with pretrained
VLM foundation model

RT-2
Encoders and VLM backbone:
• VLM: PaLM-E, PaLI-X
Action Output
• each action dimension in RT-1 is discretized into 256
bins
• 1-3Hz for base model; 5Hz for small model
• Language style action output format: “terminate
Δposx Δposy Δposz Δrotx Δroty Δrotz
gripper_extension”
• Only predict one-step action (not trajectories as in
ACT and DP), as tokens.

RT-2
Model Size:
• 5B and 55B PaLI-X
• 12B PaLM-E
Training
• Co-finetuning with robotic action data and VLM data
on pretrained large VLM model
• from 270k to 1M gradient step depending on the batch
size
Dataset
• VLM dataset and RT-1 robotic dataset
Others:
• Add action modality to a pretrained VLM; while RT-1
is an imitation learning with language condition
• Use pretrained foundation VLM model as backbone;

RT-2
Demo with RT-2

Other RT Series: RT-X
RT-1 and RT-2 trained with Open-X Embodiment
dataset
• More than 1M robotic trajectories with more 22
robots
• Dataset details will be discussed later
Models:
• RT-1-X: 35M model (implemented in jax)
• RT-2-X: 5B and 55B model

Other RT Series: RT-H
RT with Hierarchy
• Add a VLM for motion instruction generation
• Motion instruction used in VLA
• VLM: leverage a single VLM for both queries based
on RT-2

Other RT Series: Auto RT
Framework for deploying general robotics
• Propose a system (or pipeline) that deploys robots into
life scenario,
• using mode or tele-op for various generated tasks
• with continues learning loop
• Deploying 20+ google robots
Other remaining RT series
• SARA-RT, RT Trajectory, and etc.

Octo
General (smaller compared to RT-2) robotic model

Octo
Encoders:
• Language: t5-base (111M)
• Vision: shallow conv + 16*16 patch, not pretrained,
but the author suggested they should use pretraining
vision data
Transformers
• Octo-Small with a transformer backbone that mirrors
the size of a ViT-S, and Octo-Base with a transformer
backbone that mirrors the size of a ViT-B
Action Output
• Action token sequences from transformer
• Diffusion policy decoder, which works very well in
Octo
• Action chunking
• Action head can be changed for finetuning new tasks
Others:
• Model size:
• Octo-base: 93M, Octo-small: 27M

Octo
Transformer based VLA model
• Not from a pretrained foundation VLM model
Generalization
• Designed to be general to various robot and vision
input
• Deploying to different robot
• Support zero shot and finetuning
Implementation
• Code in Jax and Flax linen#
Talk
• CORL workshop*
# https://github.com/octo-models/octo/tree/main/octo/model *https://www.youtube.com/watch?v=ELUMFpJCUS0; 4:40:00
Training
• The ViT-B was trained for 300k steps with a batch
size of 2048 using a TPU v4-128 pod, which took 14
hours
• Finetuning run of the same model on a single NVIDIA
A5000 GPU with 24GB of VRAM takes
approximately 5 hours

Octo Repo
https://github.com/octo-models/octo/tree/main/octo/model
https://github.com/octo-models/octo/blob/main/examples/01_inference_pretrained.ipynb

OpenVLA
Open sourced VLA (VLM + Action) model

OpenVLA
Prismatic VLM Backbone
• Prismatic-7B VLM: a 600M-parameter visual encoder,
a small 2-layer MLP projector, and a7B-parameter
Llama 2 language model backbone
• a two-part visual encoder, consisting of pretrained
SigLIP and DinoV2 models. SigLIP, DinoV2, and
Llama 2 do not release details about their training data
• Prismatic VLM is fine-tuned on top of these
components using the LLaVA 1.5 data mixture
• Formulate the action prediction problem as a “vision-
language” task,
• Input: observation image and a natural language task
instruction
• Output: a string of predicted robot actions
Action decoding, similar to RT2
• discretize each dimension of the robot actions
separately into one of 256 bins.
• For each action dimension, set the bin width to
uniformly divide the interval between the 1st and 99th
quantile of the actions in the training data.
• simply overwriting the 256 least used tokens in the
Llama tokenizer’s vocabulary

OpenVLA
Training
• Action finetune with Open-X dataset, no co-
finetuning with VLM data (RT-2)
• 21500 A100 training hours, batch size 1024;
• Finetune parameters and GPU memory
• With LoRA, fine-tune OpenVLA on a new task within
10-15 hours on a single A100 GPU
Inference:
• bfloat16 precision model runs at approximately 6Hz
on one NVIDIA RTX 4090 GPU

OpenVLA
Training:
• Fine-tuning a pretrained Prismatic-7B VLM
• Firstly trained and evaluated on BridgeData V2 for
initial experiments,
Other VLM Backbones:
• Apart from Prismatic, we tested fine-tuning IDEFICS-
1 and LLaVA for robot action prediction.
• LLaVA and IDEFICS-1 performed comparably on
tasks with only one object in the scene
• LLaVA demonstrated stronger language grounding in
tasks that involved multiple objects in the scene
Action decoding, similar to RT2
• we discretize each dimension of the robot actions
separately into one of 256 bins. For each action
dimension, we set the bin width to uniformly divide
the interval between the 1st and 99th quantile of the
actions in the training data.
• simply overwriting the 256 least used tokens in the
Llama tokenizer’s vocabulary

OpenVLA
Ablation on dataset and vision head Generalization
Main results on BridgeData V2 WidowX robot

OpenVLA Repo
Adding a VLA Model to Prismatic VLM:
• Github diff *
Prismatic in OpenVLA
• Conf: model components
• Models: backbones, vlas, vlms
• Others:
• Vla: dataset and action tokenizer
https://github.com/TRI-ML/prismatic-vlms/compare/main...openvla:openvla:main

OpenVLA Repo
Adding a LLM Backbone:
• Qwen2.5-0.5b*
Add a Backbone
*https://github.com/openvla/openvla/compare/main...Stanford-ILIAD:openvla-mini:main

OpenVLA Code
OpenVLA class

OpenVLA Config

OpenVLA Config

Summary of VLA Part 1
VLM and VLM historical works

Summary of VLA Part 1
VLA:
• Pretrained VLM with robotic action data
• Action as token
• Policy head
• Smaller model trained with robotic data
• Language conditioned model (arguably VLA)
• Smaller backbone (Octo)
Interleaved method deal with sequence in VLM, while policy head deal with sequence in itself
Towards Generalist Robot Policies: What Matters in Building Vision-Language-Action Models
Vision-language-action models (VLAs) are commonly defined as models fine-
tuned from pre-trained large-scale vision language models (VLMs) using
imitation learning

Summary of VLA Part 1
VLA relevant works
Towards Generalist Robot Policies: What Matters in Building Vision-Language-Action Models

Summary of VLA Part 1
Findings in VLA Design
Towards Generalist Robot Policies: What Matters in Building Vision-Language-Action Models

## 推荐学习资源

- [MoveIt2 官方文档](https://moveit.picknik.ai/)
- [AnyGrasp 相关论文](https://arxiv.org/abs/2302.04693)
- [Diffusion Policy (arXiv:2303.17792)](https://arxiv.org/abs/2303.17792)
- [A Mathematical Introduction to Robotic Manipulation](https://www.cds.caltech.edu/~murray/books/MLS/pdf/mls94-complete.pdf)
- [ROS2 官方文档](https://docs.ros.org/en/rolling/)

## 关联技能点

→ `grasp-6dof`、`contact-mech`、`dexterous`、`kinematics`、`proprio-fusion`、`il`

