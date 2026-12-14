+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "贝叶斯滤波与状态估计"
skill_id = "ad-filter"
level = "进阶"
status = "planned"
date = "2026-12-14"
updated = "2026-12-14"
updated_at = "2026-12-14 00:15"
version = 10
description = "贝叶斯滤波与状态估计：KF/EKF/UKF/ESKF、因子图优化、IMU 预积分、多传感器融合，含对比表与面试追问链。"
math = true
+++

# 贝叶斯滤波与状态估计

> **等级**：进阶 ｜ **子领域**：数学与控制 ｜ **技能 ID**：`ad-filter`

## 技能概述

自动驾驶的**定位与状态估计**要融合 IMU、GNSS、轮速计、相机、LiDAR 等多源传感器，在噪声与延迟中给出准确、平滑、高频的位姿。核心方法分两派：**递归滤波**（KF/EKF/UKF/ESKF，逐步预测-更新）与**滑窗优化**（因子图 + 贝叶斯树，批量平滑）。IMU 预积分把高频 IMU 数据压缩成帧间约束，是多传感器紧耦合的关键。理解这些方法是掌握 SLAM（见 `slam`）、组合导航和控制反馈的基础。

主线：**贝叶斯递推 → 线性/非线性滤波 → 误差状态 ESKF → IMU 预积分 → 因子图优化与融合**。

```mermaid
flowchart TD
    A[多传感器<br/>IMU/GNSS/轮速/视觉] --> B[预测: 运动模型<br/>IMU 预积分]
    B --> C[更新: 观测模型]
    C --> D{滤波 or 优化?}
    D -->|递归| E[KF/EKF/UKF/ESKF]
    D -->|滑窗| F[因子图 + 非线性优化]
    E & F --> G[位姿/速度/偏置估计]
    G --> H[反馈给控制/规划]
```

## 卡尔曼滤波家族

标准 KF 处理线性高斯系统，两步递推：

- **预测**：$\hat x^-_k=F\hat x_{k-1}+Bu_k,\quad P^-_k=FP_{k-1}F^T+Q$
- **更新**：$K_k=P^-_kH^T(HP^-_kH^T+R)^{-1},\quad \hat x_k=\hat x^-_k+K_k(z_k-H\hat x^-_k)$

$Kalman Gain\ K$ 权衡预测与观测的可信度（由 Q/R 噪声协方差决定）。

| 方法 | 适用 | 做法 | 特点 |
| --- | --- | --- | --- |
| KF | 线性高斯 | 解析递推 | 最优、计算小 |
| EKF | 弱非线性 | 一阶雅可比线性化 | 常用，但强非线性会发散 |
| UKF | 非线性 | Unscented 变换采 sigma 点 | 无需雅可比，精度高于 EKF |
| ESKF | 非线性（机器人常用） | 估计**名义状态+误差状态** | 误差小、线性化更准、处理姿态流形 |

## ESKF 为什么适合机器人

- **误差状态小**：把状态拆成名义值（大，积分得到）+ 误差值（小，滤波估计），在小量上线性化，误差远小于直接对大状态线性化；
- **姿态在流形上**： Rotation 用李代数 $\mathfrak{so}(3)$ 表示小误差（$\delta\theta$），避免欧拉角奇异与归一化问题；
- **更新后注入**：滤波得到误差状态后注入名义状态并**重置误差为零**，保持误差始终小；
- 是 LIO/VIO（LiDAR/视觉惯性里程计）的主流选择（见 `slam`、`proprio-fusion`）。

## IMU 预积分

IMU 频率高（100-200Hz），直接把每个 IMU 时刻作为优化变量太重。预积分把**两个关键帧之间**的 IMU 测量积分成相对运动约束（相对位置/速度/姿态），作为因子图中的一条边：

- 好处：关键帧间只需一个约束，大幅减少优化变量；
- 难点：预积分值依赖初始偏置，偏置更新后要用一阶近似校正预积分量；
- 与视觉/LiDAR 帧时间在关键帧对齐，实现紧耦合。

## 因子图优化

把状态估计表述为**最大后验估计（MAP）**：最小化所有观测残差的加权平方和

$$\min_{\mathbf{x}}\sum_i \|\mathbf{r}_i(\mathbf{x})\|^2_{\Sigma_i}$$

用因子图表示变量与约束，滑窗 + 边际化（Schur complement）控制规模，GTSAM/Ceres 是常用库（见 `slam`）。相比 EKF，优化方法能**反复线性化、利用滑窗信息、处理滞后观测**，精度更高但计算更重。

## 多传感器融合

- **松耦合**：各传感器独立算出位姿再融合（简单、信息损失）；
- **紧耦合**：原始观测（像素/点/IMU）联合优化（精度高、复杂）；
- **时间同步与标定**：外参（传感器相对位姿）、内参、时间偏移必须准确，否则融合反而变差（见 `coord`、`slam`）。

## 面试追问链

1. **Q**：EKF 为什么在强非线性下会失效？
   **A**：EKF 用一阶雅可比在当前估计点线性化，强非线性或初始误差大时线性化误差大，协方差被低估导致滤波发散。UKF/粒子滤波或迭代优化更稳健。
2. **Q**：ESKF 相比直接用 EKF 估姿态好在哪？
   **A**：ESKF 估计小的误差状态，线性化点在误差为零附近，误差更小更准；姿态误差用李代数表示，避免欧拉角奇异，处理后重置保持误差小。
3. **Q**：为什么要做 IMU 预积分而不是逐条优化？
   **A**：IMU 频率远高于关键帧，逐条作为变量会让优化规模爆炸。预积分把帧间 IMU 压缩成一个相对约束，既保留信息又大幅降低变量数。
4. **Q**：滤波方法和优化方法（因子图）怎么选？
   **A**：滤波递归、计算轻、实时性好；滑窗优化精度高、能处理滞后与回环但更重。工程上常用滤波做实时前端、优化做后端精修。

<!-- course-full-migration:phyai:09-机器人学中的状态估计-9aa3590d -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 09-机器人学中的状态估计 · 第1讲概述

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8
机器人学中的状态估计
Timothy Barfoot 著 高翔,谢晓佳等 译
Slides by Xiang Gao
2020年春
机器人学中的状态估计 1

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8
第1讲 概述与基础知识
• 状态估计简介
• 概率密度函数
• 高斯概率密度函数
机器人学中的状态估计 2

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8
状态估计简介
机器人学中的状态估计 3

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8
状态估计简介
• 本课程内容:
• 状态估计问题的概念、方法和理解
• 三维空间下的状态估计问题
• 矩阵李群与李代数
• 状态估计的应用
• 课程使用的教材:《机器人学中的状态估计》,Tim Barfoot著
• 重点的内容:状态估计理论、李群李代数
• 忽略的内容:连续时间部分
• 在原书基础上补充一些推导过程和前后内容的串讲
• 我会根据自己体验,介绍各部分内容的用处,略过一些复杂的、实用性不大的内容
• 需要时会手推一部分公式
• 请尽可能买一本英文或中文版教材,习题主要来自教材
机器人学中的状态估计 4

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8
状态估计简介
• 课程大纲
• 第1讲 概述与基础知识
• 第2讲 线性高斯系统的状态估计问题
• 第3讲 非线性非高斯系统中的状态估计
• 第4讲 偏差和外点的处理
• 第5讲 三维几何学
• 第6讲 矩阵李群
• 第7讲 应用:位姿估计问题
• 第8讲 应用:位姿和点的估计问题
本课程的一些忠告:
 课程有很多公式(全书有一千多个,每章两三百个)
 课上用的大部分会推出来(但是不保证你能马上看懂)
 最好留一点时间预习和复习
 课外内容请根据自己时间酌量补充
进一步,
 有耐心
 掌握推导的方法而不是过程
 培养对公式的感觉
 记住结论和结论的意义
机器人学中的状态估计 5

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8
第1讲 概述与基础知识
机器人学中的状态估计 6
• 状态估计简介
• 概率密度函数
• 高斯概率密度函数
• 高斯过程

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8
• 机器人、无人机、自动驾驶汽车是如何运动的?
1. 目标位置在前方1米
2. 控制算法给出前进指令
3. 控制对象实际前进
4. 观测到系统实际前进的距离,反馈给控制算法
控制对象 系统状态目标状态 控制算法
两大实际问题:控制(control)和
状态估计(state estimation)
机器人学中的状态估计 7
状态估计简介
状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8
• 状态估计简史
• 状态估计是个古老的问题,早期的航海图、指南针、六分仪都是状
态估计的鼻祖
• 1801年,高斯提出了最小二乘法,用于估计谷神星(Ceres)的位置
• 1960年,卡尔曼发表线性高斯系统下的卡尔曼滤波器
• NASA在阿波罗登月着陆过程中,使用卡尔曼滤波器估计自身位置
机器人学中的状态估计 8
状态估计简介

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8
• 什么是状态估计
• 状态估计就是理解传感器的本质
• 传感器
• 以一定精度测量物理变量
• 状态估计问题:如何以最好的方式利用已有传感器
机器人学中的状态估计 9
状态估计简介

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8
• 传感器分类
• 内感受型(interoceptive)
• 测量自身的数据,例子:加速度计、陀螺、轮式编码器
• 外感受型(extroceptive)
• 测量外部数据,例子:GPS、相机、激光
• 外感受型测量角度和位置,内感受型测量速度、角速度、加速度等
• 实用的状态估计系统同时利用内感受型和外感受型传感器
• 状态估计,是根据系统的先验模型和测量序列,对系统内在状态进行重构的问题
机器人学中的状态估计 10
状态估计简介

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8
• 课程内容与书本内容对应关系
• 第一部分 状态估计机理 第1-4课
• 第二部分 三维空间运动机理 第5-6课
• 第三部分 应用 第7-8课
• 由于每节课内容可能不一样多,部分课程可能分割成两节,视讲课时间而定
• 课后布置一定量作业,课内外时间占比约1:5-1:7左右,请留出一定时间完成作业
• 课程和作业均以理论推导为主,不含编程
机器人学中的状态估计 11
状态估计简介

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8
机器人学中的状态估计 12
• 数学符号说明
状态估计简介

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8 机器人学中的状态估计 13
第1讲 概述与基础知识
• 状态估计简介
• 概率密度函数
• 高斯概率密度函数
• 高斯过程

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8
• 为什么要从概率密度函数开始谈?
• 系统的状态通常由一个随机变量描述,我们从它的分布情况了解系统的状态信息
• 多数系统使用高斯分布来刻画系统状态,因此高斯分布在状态估计中占据重要地位
• 我们先讨论概率密度函数的一般性质,再介绍高斯分布里对应的性质
• 本章是后续所有章节的基础,请务必掌握
机器人学中的状态估计 14
概率密度函数

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8
• 本节我们回顾概率学的基础知识,简单说明在后面用到的地方
• 概率密度函数:
• 这个称为全概率公理
• 注:(1) 这是PDF不是概率 (2) 这里不讨论概率定义问题
机器人学中的状态估计 15
概率密度函数

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8
• 概率密度函数在某区间的积分即为概率:
• 如果x表达某种状态,也称为x在该区间下的可能性/似然(likehood):
机器人学中的状态估计 16
概率密度函数

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8
机器人学中的状态估计 17
• 条件概率:
• 联合概率:
• 联合概率也满足全概率公理:
概率密度函数

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8
• 贝叶斯公式:联合=条件*边缘
• 另一形式:
• 赋予该式物理意义:x=状态,y=传感器读数,p(y|x)=传感器模型,p(x|y)=状态估计
18
概率密度函数
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8
• 贝叶斯公式:
• 分母p(y)难以直接计算:
• 物理意义为所有读数的分布(例:一张图像有猫的概率是多大?)
• 实用当中不会直接描述p(x|y)的分布,通常取某些近似形式(特指高斯)
19
概率密度函数
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8
• 复杂的分布难以描述,奈何?
• 使用一些简单的性质来刻画这个分布
• 矩(moments)
• 0阶矩恒等于1
• 1阶矩称为期望(Expectation):
• 2阶矩称为协方差(Covariance):
• 3阶和4阶称为偏度(skewness)和峰度(kurtosis)
20
概率密度函数
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8
• 若只用1阶和2阶矩刻画某个分布,实际上等同于将它近似为高斯分布
• 如何估计某个随机变量的矩?——通过样本
• 每次传感器测量数据就是一个变量的样本(measurement)
• 如果有很多样本,就可以计算该随机变量的1和2阶矩:
N-1称为贝塞尔修正
机器人学中的状态估计 21
概率密度函数

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8
机器人学中的状态估计 22
• 随机变量的统计独立性
• 以及不相关性:
• 独立性可推出不相关性,反之不行
• 对于高斯分布来说,独立性=不相关性
概率密度函数

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8
• 归一化积(Normalized product)
• 有时候我们会考虑状态x的多个估计分布之融合
• 若 和 是关于x的两个分布,那么它们的归一化积为
• 其中η为归一化因子。
• 归一化积在多传感器融合中十分有用!
 这种因子我们之后还会见到。它通常是一个数,某些情况下为常数,
用于保证概率积分为1。
 大部分情况下我们不关心这个常数的具体取值。
机器人学中的状态估计 23
概率密度函数

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8
• 为什么状态的多次估计分布之融合可以用归一化积描述?
• 假设状态为x,且 ,y2 是两次测量,那么根据这两次测量可以估计x的分布:
• 由贝叶斯公式:
• 假设测量是独立的:
y1
代回上式:
那么,若p(x)为均匀分布, η就为常数
机器人学中的状态估计 24
概率密度函数

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8
• 香农信息(Shannon Information):刻画某个随机变量的不确定性
• 例子:明天90%概率下雨,香农信息=0.325,明天50%概率下雨,香农信息=0.693
• 两个随机变量之间还可以定义互信息(mutual information)
• 显然,变量独立时,互信息为0;不独立时:
 或称负熵,描述分布的混乱程度
机器人学中的状态估计 25
概率密度函数

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8
• 克拉美罗下界和费歇尔信息量(略)
机器人学中的状态估计 26
概率密度函数

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8 机器人学中的状态估计 27
第1讲 概述与基础知识
• 状态估计简介
• 概率密度函数
• 高斯概率密度函数
• 高斯过程

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8
• 下面来介绍高斯概率密度函数的对应性质,以及高斯分布自身的一些特性。
• 一维高斯分布:
• 思考:为何高斯分布积分为1?
机器人学中的状态估计 28
高斯概率密度函数

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8
• 多维高斯分布:
• 均值和协方差的计算:
机器人学中的状态估计 29
高斯概率密度函数

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8
• 思考:为何协方差矩阵是对称正定矩阵?是人为规定的吗?
• 考虑标准正态分布:、
• 对变量作可逆线性变换:
• 代入后可发现:
• 由于A是可逆的,所以协方差是对称正定的
• 但是估计出来的协方差不能保证正定性
 一般的多维分布可看成标准分布加上了一次线性变换
 协方差描述了线性变换的情况
机器人学中的状态估计 30
高斯概率密度函数

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8
• Isserlis定理(略,用到时再推)
机器人学中的状态估计 31
高斯概率密度函数

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8
• 联合高斯分布:
• 由于协方差总是对称正定的,所以:
• 我们总可以把联合分布写成条件概率与边缘概率之乘积:
 这件事称为边缘化,或者高斯推断
 它是后续很多内容的理论基础
机器人学中的状态估计 32
高斯概率密度函数

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8
• 下面演示高斯分布如何进行边缘化
• 对于联合的高斯协方差矩阵,进行对角化:
• 两边取逆:
 这个也称舒尔补或者矩阵打洞
 可以看成对左侧矩阵进行高斯消元,然后把基础变换阵挪到右侧
机器人学中的状态估计 33
高斯概率密度函数

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8
• 把取逆形式代入高斯分布:
机器人学中的状态估计 34
高斯概率密度函数

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8
• 简单写为:
• 实际用途:
• 已知联合分布p(x,y)和p(y),求p(x|y)
• 这个过程中,均值作出了调整,方差变小了
例子:已知上个时刻状态和此时刻的观测,求此时刻的状态?
• 该方法称为高斯推断,是后续内容重要基础
 联合分布
 条件分布
 边缘分布
x y x|y
机器人学中的状态估计 35
高斯概率密度函数

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8
• 高斯分布的独立性和不相关性
• 高斯分布的不相关性等价于独立性
• 不相关性:由定义
• 为零,于是由上页第2行:
• 得p(x|y)=p(x),反之亦然,于是独立
• 所以对高斯分布,谈论不相关和独立是一个意思。
 但对于一般分布,独立性意味着x和y之间不存在任何关系,
相关性则是存不存在线性关系
机器人学中的状态估计 36
高斯概率密度函数

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8
• 高斯分布的线性变换
• 考虑一个高斯随机变量:
• 它有一个线性变换:
• 那么y的均值和方差为:
机器人学中的状态估计 37
高斯概率密度函数

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8
• 高斯分布的归一化积
• K个不同高斯分布的归一化积为:
• 提取x的二次项系数和一次项系数,得:
 该式可视为多个高斯分布之融合
机器人学中的状态估计 38
高斯概率密度函数

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8
• Sherman-Morrison-Woodbury(SMW)恒等式
• SMW是一组常用的矩阵变换恒等式,在卡尔曼滤波中用来化简矩阵乘积之逆
• SMW的推导:对于任意可逆矩阵,总可以用初等变换将其变成LDU或UDL形式:
机器人学中的状态估计 39
高斯概率密度函数

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8
• 对LDU和UDL式分别求逆:
• 比较各块,即得SMW恒等式:
 这四个都可以用
 从左到右或从右到左都可以
 很灵活
 1和2,3和4是对称的,记两个即可
机器人学中的状态估计 40
高斯概率密度函数

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8
• 高斯分布的非线性变换:考虑 y=g(x),x为高斯分布
• 那么 ,其中g()是一个非线性映射,且受噪声为R的干扰
• 这种情况难以一概而论,试看简单的一维例子。
• 显然
 p(y)不再是高斯分布
 思考:为什么p(y|x)是高斯分布?为什么
它的均值是g(x)?
 这里默认R是对称正定的
机器人学中的状态估计 41
高斯概率密度函数

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8
• 很多时候x甚至不能解析地写成y的表达式
• 通常的处理方式是:在某个工作点处(例如x的均值)进行线性化,近似地看成线性变换
 G是这个点的雅可比
 一维情形
机器人学中的状态估计 42
高斯概率密度函数

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8
• 高维情形,设 且 ,有:
补全积分里的平方项,得:
 第二项与x无关,移出积分。
 第1项是关于x的积分,积完后得一个数,与η合并
 最后剩下蓝框里的部分
 为什么要这样定义这个F?
 为了凑平方的交叉项系数
机器人学中的状态估计 43
高斯概率密度函数

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8
• 于是得:
• y的高斯分布为:
 注意有
 而且: F = GTR−1G + Σxx−1 −TGTR−T
= GTR−1G + Σxx−1 −1GTR−1
 SMW(a)式:
机器人学中的状态估计 44
高斯概率密度函数

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8
• 高斯分布的香农信息
• 高斯分布的互信息
• 高斯分布的克拉美罗下界
• 高斯过程
• 以上均略,感兴趣同学可自行研读
机器人学中的状态估计 45
高斯概率密度函数

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8
1. 证明高斯分布积分为1,即:
2. 课本习题第1,4,5,6题。
1 = ඲
−∞
+∞
1
2πσ2 exp − x − μ 2 2σ2 dx
机器人学中的状态估计 46
习题

<!-- course-full-migration:phyai:09-机器人学中的状态估计-ac881805 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 09-机器人学中的状态估计 · 第2讲 线性系统中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/15 机器人学中的状态估计 1
机器人学中的状态估计
Timothy Barfoot 著 高翔,谢晓佳等 译
Slides by Xiang Gao
2020年春

State Estimation for Robotics: a Matrix Lie Group Approach
• 离散时间的批量估计
• 离散时间的递归平滑算法
• 离散时间的滤波算法
• 连续时间的批量估计
2020/4/15 机器人学中的状态估计 2
第2讲 线性高斯系统的状态估计问题

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/15 机器人学中的状态估计 3
第2讲 线性高斯系统的状态估计问题
• 离散时间的批量估计
• 离散时间的递归平滑算法
• 离散时间的滤波算法
• 连续时间的批量估计

State Estimation for Robotics: a Matrix Lie Group Approach
• 上节课中,我们介绍了:
• 概率密度函数的定义和各种性质
• 这些性质在高斯分布上的情况
• 高斯推断
• 高斯分布的线性变换和非线性变换,非线性变换的线性化
2020/4/15 机器人学中的状态估计 4
离散时间的批量估计问题

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/15 机器人学中的状态估计 5
• 本节课的内容:
• 线性高斯系统
• 批量问题的解法
• 递归式问题的解法
• 卡尔曼滤波器
离散时间的批量估计问题

State Estimation for Robotics: a Matrix Lie Group Approach
• 考虑离散时间的线性时变系统(Discrete-time, linear, time-varying)
• 各个变量含义:
2020/4/15 机器人学中的状态估计 6
离散时间的批量估计问题
而且:
• 除了 以外,其他变量都是随机变量
• 各时刻的噪声都不相关
• A称为转移矩阵
• C称为观测矩阵

State Estimation for Robotics: a Matrix Lie Group Approach
• 除系统模型之外,还知道:
• 状态估计问题:通过初始状态、各时刻的观测数据、输入数据,估计系统的真实状态
 带下帽子的变量称为先验,上帽子称为后验
2020/4/15 机器人学中的状态估计 7
离散时间的批量估计问题

State Estimation for Robotics: a Matrix Lie Group Approach
• 状态估计问题的分类:
• 系统是否为线性的? 线性系统/非线性系统
• 噪声是否为高斯的? 高斯系统/非高斯系统
• 问题是批量式还是递归式? Batch/Recursive方法
• 我们从最简单批量线性高斯系统(Batch Linear Gaussian)开始介绍,逐步扩展范围
• 对于批量LG系统,有两类方法可以估计其状态:
1. 贝叶斯推断(Bayesian Inference)
2. 最大后验估计(Maximum A Posteriori, MAP)
• 接下来我们分别介绍这两种方法。先讲MAP方法,再讲贝叶斯方法。
2020/4/15 机器人学中的状态估计 8
离散时间的批量估计问题

State Estimation for Robotics: a Matrix Lie Group Approach
• 1. MAP方法:已知输入和观测时,求最大概率的状态
• 把这种不带下标的变量定义为宏观变量:
• 首先用贝叶斯公式重写目标函数:
 分母与x无关,舍去
2020/4/15 机器人学中的状态估计 9
离散时间的批量估计问题

State Estimation for Robotics: a Matrix Lie Group Approach
• 由于各时刻观测、输入的噪声都是无关的,上面两个项可以因式分解:
• 同时,对目标函数取对数,对数是个单调映射,不影响最优解:
• 这时因子相乘变成了对数项相加
2020/4/15 机器人学中的状态估计 10
离散时间的批量估计问题

State Estimation for Robotics: a Matrix Lie Group Approach
• 高斯分布取对数之后有较好形式:
舍掉与x无关的那些项,定义:
于是目标函数变为求这个式的最小化:
这个问题就是常见的无约束最小二乘
2020/4/15 机器人学中的状态估计 11
离散时间的批量估计问题

State Estimation for Robotics: a Matrix Lie Group Approach
• 写成更紧凑的矩阵形式(提升形式):
• 把运动和观测写在一起:
z = Hx + W
2020/4/15 机器人学中的状态估计 12
离散时间的批量估计问题

State Estimation for Robotics: a Matrix Lie Group Approach
• 提升形式目标函数:
• 它是个二次的,求其最小值,只要令自变量导数为零:
• 于是就解析地得到了最优解
• 这个解等价于经典的批量最小二乘法,也等价于固定区间平滑算法,或者也等价于伪逆
• 由于上一页里H具有特殊的稀疏结构,这个问题也有特殊的解法,不需要暴力算矩阵求逆
2020/4/15 机器人学中的状态估计 13
离散时间的批量估计问题

State Estimation for Robotics: a Matrix Lie Group Approach
• 最小二乘的直观解释
• 最小二乘系统可视为弹簧-重物系统,其最优解对应系统最小能量状态
• 可以想象成松开手后,系统最终的稳定状态
2020/4/15 14机器人学中的状态估计
离散时间的批量估计问题

State Estimation for Robotics: a Matrix Lie Group Approach
• 2. 贝叶斯推断
• 在LG系统中,可以根据运动方程和观测方程显式写出状态变量分布的变化过程
• 提升形式里,右侧只有v和w,容易求得其均值和协方差:
单个时刻:
提升形式:
 思考:v是什么形式?
 此处v是确定的,w是高斯的,因此为高斯分布的线性变换
2020/4/15 15机器人学中的状态估计
离散时间的批量估计问题

State Estimation for Robotics: a Matrix Lie Group Approach
• 因此,先验部分写为:
• 先验的意思是:仅考虑运动方程时的条件概率分布
• 再看观测模型:
• 于是联合分布写为:
单次观测 提升形式
 已知v时,x的先验分布已经确定,于是y的分布
亦可确定
2020/4/15 机器人学中的状态估计 16
离散时间的批量估计问题

State Estimation for Robotics: a Matrix Lie Group Approach
• 已知联合分布,欲求条件分布,如何求?
• 还记得上一节的高斯推断吗?联合=条件 * 边缘
• 逐一代入,立得:
 联合分布
 条件分布
 边缘分布
高斯推断
2020/4/15 机器人学中的状态估计 17
离散时间的批量估计问题

State Estimation for Robotics: a Matrix Lie Group Approach
• 代入SMW式进行化简:
• 得到:
 SMW(a)和(c)式
2020/4/15 机器人学中的状态估计 18
离散时间的批量估计问题

State Estimation for Robotics: a Matrix Lie Group Approach
• 来整理这里的均值项和协方差:
• 由于A的结构,A逆有特殊形式:
得:
均值部分:
2020/4/15 机器人学中的状态估计 19
离散时间的批量估计问题

State Estimation for Robotics: a Matrix Lie Group Approach
• 按照均值式:
• 定义一些矩阵:
• 于是得:
• 这个结论与MAP结果完全一致!
 回到MAP页
2020/4/15 机器人学中的状态估计 20
离散时间的批量估计问题

State Estimation for Robotics: a Matrix Lie Group Approach
• MAP结果和贝叶斯推断结果一致,说明了什么?
• MAP只关心达到最大后验概率的一个点,这个点的状态称为MAP估计
• 而贝叶斯推断写出了p(x|y,v)的完整形式,它是一个高斯分布,其均值与MAP估计相等;同时,给出了这个
估计的协方差
• 如果我们只关心状态估计变量取值,那么MAP给出了后验分布的模(Mode),贝叶斯推断给出了均值
• 而在LG系统中,二者是一样的,使得这两类方法给出了同样的结果
2020/4/15 机器人学中的状态估计 21
离散时间的批量估计问题

State Estimation for Robotics: a Matrix Lie Group Approach
• LG系统最优估计什么时候存在?什么时候唯一?
• 显然这要求左侧部分可逆;
• x的维度:每时刻状态维度为N,共 0, ... , K 总计K+1个时刻,因此 dim(x)=N(K+1)
• 所以可逆性要求:
• 又由于协方差矩阵的对称正定性,即要求:
• H的具体形式取决于问题有没有0时刻的先验条件,对其分类讨论之。
2020/4/15 机器人学中的状态估计 22
离散时间的批量估计问题

State Estimation for Robotics: a Matrix Lie Group Approach
• 1. 存在先验条件
• 显然这个是满秩的(每行有非零块打头),所以只要有先验,最优解就是存在的(且唯一)
• 大前提是噪声协方差为对称正定阵(默认成立)
2020/4/15 机器人学中的状态估计 23
离散时间的批量估计问题

State Estimation for Robotics: a Matrix Lie Group Approach
• 2. 不存在先验
• 这个矩阵阶梯部分必然是满秩的,主要问题在于第一行
• 把第一行挪到最后 ,不影响矩阵的秩
• 然后,用第一行乘 加至最后一行,再用第二行乘
加至最后一行,依此类推;这些都是初等行变换,不影响
矩阵求秩
• 于是得:
2020/4/15 机器人学中的状态估计 24
离散时间的批量估计问题

State Estimation for Robotics: a Matrix Lie Group Approach
• 最后判定条件为:
• 如果系统为时不变的,即A,C矩阵随时间不变,且K>>N,那么:
• 这里要用到卡莱-哈密顿定理(Caylay-Hamilton Theory),该定理说明,矩阵A满足自身的特征方程
• 把rank里面部分称为能观性矩阵:
• 能观性矩阵满不满秩,可作为唯一解存在性判断条件
 矩阵特征方程:
是一个关于λ的N次方程。
 Caylay-Hamilton引理说明,把A代入特征方程后,仍然成立
 这说明A的零次、一次、直到N次是线性相关的,进而大于N
次都可以写成0至N-1次的线性组合
det λI − A = 0
2020/4/15 机器人学中的状态估计 25
离散时间的批量估计问题

State Estimation for Robotics: a Matrix Lie Group Approach
• 能观性的直观解释:能否通过观测变量唯一地确定系统状态
• 相应地,自控理论中还有能控性的讨论,但状态估计问题中不涉及控制
 不能观:存在一个或多个自由度无法确定
2020/4/15 机器人学中的状态估计 26
离散时间的批量估计问题

State Estimation for Robotics: a Matrix Lie Group Approach
• MAP估计的协方差
• 有时候,除了拿到MAP解之外,我们还关心MAP解的置信度(协方差)
• 实际上,在贝叶斯推断时,已经给出了后验协方差的形式:
• 所以,实际上这个方程左侧的系数矩阵即为协方差之逆:
 所以大家以后可以不用再问MAP解置信度怎么算的问题了
2020/4/15 机器人学中的状态估计 27
离散时间的批量估计问题

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/15 机器人学中的状态估计 28
• 离散时间的批量估计
• 离散时间的递归平滑算法
• 离散时间的滤波算法
• 连续时间的批量估计
第2讲 线性高斯系统的状态估计问题

State Estimation for Robotics: a Matrix Lie Group Approach
• 很多在线问题当中(比如定位),我们有上一个时刻的先验估计,希望通过这个时刻的控制和观测,计算这个时
刻的状态估计
• 下面我们来推导递归问题的解法。
• 为了推出递归算法,首先来看批量问题的一种特殊的解法。批量问题的核心是解线性方程:
• 之前我们提到左侧矩阵不必蛮力求解,因为它有特殊结构(三对角块):
 这一步请同学们务必自己验证一下(只需验证有无即可)
2020/4/15 机器人学中的状态估计 29
离散时间的递归平滑算法

State Estimation for Robotics: a Matrix Lie Group Approach
• 求解这类方程的一种方式是Cholesky分解
• 注意这只是其中一种求解的方式,当然还有其他的解方程方法
• Cholesky分解 : ,对于一般矩阵而言,L是下三角阵
• 但是对于三对角块矩阵而言,L的形式更简单:
• Cholesky解方程的手段:
• 先解: 得到d,从上往下解;
• 再解: 得到最优状态,从下往上解;
• 注意这种解法对一般线性方程也是有效的,不光是针对状态估计问题
• 这两步分别称为前向过程和后向过程(forward/backward),我们以例子来说明
• 下面几页会涉及到一些计算细节,部分公式以手写内容注明
为什么只提Cholesky而不提其他的?
 因为递归方法可以从Cholesky解法引出
2020/4/15 机器人学中的状态估计 30
离散时间的递归平滑算法

State Estimation for Robotics: a Matrix Lie Group Approach
• L的形式:
第1步是Cholesky分解:
 把这步写开,见上
2020/4/15 机器人学中的状态估计 31
离散时间的递归平滑算法

State Estimation for Robotics: a Matrix Lie Group Approach
• 对比左右块:
 这里的I是中间变量,后面要用(且有物理意义)
 解L的过程就是从上至下,把上面结果代入下面方程
 于是就解出了L
2020/4/15 机器人学中的状态估计 32
离散时间的递归平滑算法

State Estimation for Robotics: a Matrix Lie Group Approach
• 第2步,解方程 ,未知量是d
 这里q依然是中间变量(且有物理意义)
 这一串方程依然从上往下解,得到各个d
2020/4/15 机器人学中的状态估计 33
离散时间的递归平滑算法

State Estimation for Robotics: a Matrix Lie Group Approach
• 第3步,解
• 和前面基本一样:
• 但这个是从后往前的
总结:Cholesky方法共3步
1. 解L:
2. 解d:
3. 解x:
第1,2步是正向的,第3步是反向的;
整个算法由一次正向迭代和一次反向迭代组成,下面来
归纳它的过程
2020/4/15 机器人学中的状态估计 34
离散时间的递归平滑算法

State Estimation for Robotics: a Matrix Lie Group Approach
• 把中间量I和q也写进来,整理算法流程:
• 初始值:
• 前向迭代:
后向初始值:
后向迭代:
于是就得到了递归的算法流程
这个过程等价于传统的Rauch-Tung-Striebel平滑
算法,五个前向的迭代等价于著名的卡尔曼滤波器
2020/4/15 机器人学中的状态估计 35
离散时间的递归平滑算法

State Estimation for Robotics: a Matrix Lie Group Approach
• Rauch-Tung-Striebel平滑算法(RTS Smoother)
• RTS Smoother是Herber Rauch, Frank Tung, Charlotte Striebel共同提出的
• 先看前向迭代的五个式子
 由第3式解出L(k,k-1):
 代入第4式:(第2行代入第1式)
 再使用SMW化简:
 SMW(2)式:
Lk,k−1 = −Qk −1Ak−1Lk−1 −T
Ik = − −Qk −1Ak−1Lk−1 −T −Lk−1 −1 Ak−1 T Qk −T + Qk −1 + Ck TRk −1Ck
= − Qk −1Ak−1 Lk−1Lk−1 T −1 Ak−1 T Qk −T + Qk −1 + Ck TRk −1Ck
= − Qk −1Ak−1 Ik−1 + Ak−1 T Qk −1Ak−1 Ak−1 T Qk −T + Qk −1 + Ck TRk −1Ck
2020/4/15 机器人学中的状态估计 36
离散时间的递归平滑算法

State Estimation for Robotics: a Matrix Lie Group Approach
• 于是:
• 设: ,那么上式可写为两步:
• 再把它写成经典卡尔曼滤波形式,定义:
• 那么上面第2式写为:
• 此式可用于计算K
• K已经算得,那么代入上面2式,即有:
Ik = Ak−1Ik−1 −1 Ak−1 T + Qk −1 + Ck TRk −1Ck
 先验的
 后验的,或者修正的
SMW(4):
即:
 K为卡尔曼增益,上式即为协方差更新
2020/4/15 机器人学中的状态估计 37
离散时间的递归平滑算法

State Estimation for Robotics: a Matrix Lie Group Approach
• 回到前向迭代:
• 由2式:
• 由3式:
dk−1
= Lk−1 −1 qk−1 − Ak−1 T Qk −1vk
Lk,k−1
= −Qk −1Ak−1Lk−1 −T
那么:
又可以代入1式:
2020/4/15 机器人学中的状态估计 38
离散时间的递归平滑算法

State Estimation for Robotics: a Matrix Lie Group Approach
• 在qk的表达式中代入前面的定义:
• 且令:
• 于是得:
2020/4/15 机器人学中的状态估计 39
离散时间的递归平滑算法

State Estimation for Robotics: a Matrix Lie Group Approach
• 处理一下前面协方差逆的形式:
• 两侧左乘后验协方差矩阵:
• 于是得到均值更新方程:
2020/4/15 机器人学中的状态估计 40
离散时间的递归平滑算法

State Estimation for Robotics: a Matrix Lie Group Approach
• 最后来处理后向迭代
后向式两侧乘L(k-1),得:
代入前三式:
2020/4/15 机器人学中的状态估计 41
离散时间的递归平滑算法

State Estimation for Robotics: a Matrix Lie Group Approach
• 再由SMW公式:
• 且有:
2020/4/15 机器人学中的状态估计 42
离散时间的递归平滑算法

State Estimation for Robotics: a Matrix Lie Group Approach
• 综合上面的式子,我们得到经典的RTS Smoother:
With 初始值:
 前五个式子就是经典的卡尔曼滤波器
 整个过程没有任何的近似
 和批量解法本质上是一样的(核心即Cholesky分解解方程)
 不过,卡尔曼滤波器也可以从很多其他的角度推出,此处
的推导是从Cholesky解方程出发的,而卡尔曼滤波不必跟
Cholesky分解挂钩
2020/4/15 机器人学中的状态估计 43
离散时间的递归平滑算法

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/15 机器人学中的状态估计 44
• 离散时间的批量估计
• 离散时间的递归平滑算法
• 离散时间的滤波算法
• 连续时间的批量估计
第2讲 线性高斯系统的状态估计问题

State Estimation for Robotics: a Matrix Lie Group Approach
• RTS Smoother是无法在线运行的(非因果的Not causal)
• 它的后向迭代过程使用下个时刻的信息更新之前的估计
• 初始值中需要知道x(K)的后验
• 如果希望算法实时运行,就要去掉后向迭代的过程
• 接下来我们来看滤波器的推导
2020/4/15 机器人学中的状态估计 45
离散时间的滤波算法

State Estimation for Robotics: a Matrix Lie Group Approach
• 通过MAP推导卡尔曼滤波
• 因为只有前向过程,所以把下标中的f去掉
• 假设已有k-1时刻的状态均值和方差: ,目标是估计k时刻的状态:
• 这其中需要用到k时刻的输入和观测,即
• 定义:
• 那么MAP的线性方程为:
 带撇表示用k时刻数据推出k-1时刻状态
 最小二乘约束解释:既要符合先验,又要符合当前
的运动和观测
2020/4/15 机器人学中的状态估计 46
离散时间的滤波算法

State Estimation for Robotics: a Matrix Lie Group Approach
• 代入MAP最优解:
• 但是只关心x(k),所以对上式进行消元,把系数矩阵第2行第1列消去:
2020/4/15 机器人学中的状态估计 47
离散时间的滤波算法

State Estimation for Robotics: a Matrix Lie Group Approach
• 于是最优解的线性方程为:
• 定义先验和后验协方差:
• 那么:
2020/4/15 机器人学中的状态估计 48
离散时间的滤波算法

State Estimation for Robotics: a Matrix Lie Group Approach
 这就是经典的卡尔曼滤波器
 更新量可看成一个修正量,而卡尔曼增益就是它的权重
系数
 它等价于RTS的前向过程,或等价于MAP估计
 实际上也可以不写卡尔曼增益,直接用上方式子推出
返回查看
2020/4/15 机器人学中的状态估计 49
• 上式即为信息形式的卡尔曼滤波器:
• 定义卡尔曼增益:
• 我们已经推过它可以写为:
• 于是把上面式子整理为:
离散时间的滤波算法

State Estimation for Robotics: a Matrix Lie Group Approach
• 通过贝叶斯推断同样可以推出卡尔曼滤波器,过程更加简洁,下面推导之
• k-1时刻的后验分布:
• K时刻的先验由运动方程给出:
• 显然这是高斯分布的线性变换,于是有:
2020/4/15 机器人学中的状态估计 50
离散时间的滤波算法

State Estimation for Robotics: a Matrix Lie Group Approach
• 对于更新部分,使用高斯推断,联合分布为:
• 那么条件分布为:
• 在结果中代入卡尔曼增益,易得:
2020/4/15 机器人学中的状态估计 51
离散时间的滤波算法

State Estimation for Robotics: a Matrix Lie Group Approach
• 在滤波器问题中,我们看到了和批量问题中相同的结论:
• MAP和贝叶斯推断给出了同样的结果,等价于卡尔曼滤波器
• 原因依然是高斯分布的均值和模处在同一点上
2020/4/15 机器人学中的状态估计 52
离散时间的滤波算法

State Estimation for Robotics: a Matrix Lie Group Approach
• 关于卡尔曼滤波器的结论
• 卡尔曼滤波器给出了LG系统下最优线性无偏估计(Best Linear Unbiased Estimate, BLUE)
• 需要有初始状态
• 卡尔曼滤波器即RTS Smoother的前向部分
• 在非线性场合下,我们会使用扩展卡尔曼滤波器(EKF),但此时MAP、贝叶斯推断、EKF给出的结果均会
不一样
2020/4/15 机器人学中的状态估计 53
离散时间的滤波算法

State Estimation for Robotics: a Matrix Lie Group Approach
• 本次课程略去的内容:
• 3.4 连续时间批量估计问题
• 3.3.4 从增益最优化角度来看卡尔曼滤波
• 3.3.6 误差动态过程
• 3.3.7 存在性、唯一性和能观性
2020/4/15 机器人学中的状态估计 54
离散时间的滤波算法

State Estimation for Robotics: a Matrix Lie Group Approach
• 习题:课本第1,2,6题
2020/4/15 机器人学中的状态估计 55
离散时间的滤波算法

<!-- course-full-migration:phyai:09-机器人学中的状态估计-0a97f140 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 09-机器人学中的状态估计 · 课件

State Estimation for Robotics: a Matrix Lie Group Approach
机器人学中的状态估计
Timothy Barfoot 著 高翔,谢晓佳等 译
Slides by Xiang Gao
2020年春
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 2
第3讲 非线性高斯系统的状态估计问题
• 引言
• 离散时间的递归估计
• 离散时间的批量估计
• 连续时间的批量估计
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 3
第3讲 非线性高斯系统的状态估计问题
• 引言
• 离散时间的递归估计
• 离散时间的批量估计
• 连续时间的批量估计
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 4
引言
• 上一讲我们介绍了LG系统状态估计问题,得到了几个主要结论
• LG系统的MAP估计和贝叶斯推断给出了相同的结果
• 递归形式可由批量形式导出,我们以Cholesky分解作为例子,给出了前向和后向迭代,组成RTS
Smoother
• 前向部分等价于卡尔曼滤波器,而卡尔曼滤波器亦可从MAP或贝叶斯滤波形式导出
• 本讲我们主要介绍NL系统下的状态估计,主要方法有:
• 通用的贝叶斯滤波理论框架;
• NL下的MAP
• EKF、Sigma point 卡尔曼滤波(UKF)、粒子滤波
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 5
引言
• 我们知道LG系统中,贝叶斯推断的结果与MAP结果一致
• 这主要是因为高斯分布经过线性变换之后仍然为高斯分布,使得其均值与模相同
• 但是在非线性模型中,这一点并不成立
• 我们从一个简单的例子入手:双目相机模型
机器人学中的状态估计
双目相机的视差与距离成反比:
x:路标点深度;y:视差;f:焦距;b:基线;n:噪声

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 6
引言
• 考虑双目模型中,已知视差时,路标点距离的分布
• 那么,使用贝叶斯推断:
• p(y|x)是容易计算的,因为噪声服从高斯分布:
• 同时也假设先验服从高斯分布:
• 那么整件事情可以用蒙特卡洛仿真出来
机器人学中的状态估计
需要知道p(x)和p(y|x)

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 7
引言
• 确定仿真的操作顺序:
• 代入一些参数:
• 就可以得到后验估计的分布:
机器人学中的状态估计
这个实验当中几个结论:
 后验比先验更加确定了(分布更“瘦”)
 后验不是对称的,左侧低右侧高
 后验是单峰的,容易用高斯分布近似之
它体现了状态估计的思想:
 将测量结果考虑进来后,得到更加确定的后验状态分布
 但是其实这个例子取值取得并不巧,你能看出来吗?
 注意仿真和实际是不同的

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 8
引言
• MAP解就是后验分布的最高值,同时也是-ln(p(x|y))的最低值
• 由于后验分布不是对称的,因此往往不等于均值
机器人学中的状态估计
MAP目标函数:
对应的负对数形式:
搁双目模型里:

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 9
引言
• MAP的估计是否准确?
• 我们可以计算后验分布与真值之差的期望:
• 显然MAP是有偏的,因为MAP值和先验均值并不在一条线上
• 我们也可以用平均平方误差来衡量精度:
机器人学中的状态估计
 下标XN表示对X和N取样
 上面的是均值与均值之差
 下面的是个例之间的均值
这个例子中,结论是:
 第1项指标明显小很多,因为只显示了均值
与均值之差异,单次估计的正反向可以消除
 相比来说,激光的深度误差约在2cm左右

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 10
第3讲 非线性高斯系统的状态估计问题
• 引言
• 离散时间的递归估计
• 离散时间的批量估计
• 连续时间的批量估计
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 11
离散时间的递归估计
• 非线性系统下的运动方程与观测方程:
• 对应的图模型:
机器人学中的状态估计
图模型的马尔可夫性:
 给定现在时刻的状态时,未来时刻状态与过去时
刻是条件独立的
 具体地说,给定x(k-1)时,就可以递推地计算x(k)
 在NLNG系统中是否有和LG系统一样的性质呢?

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 12
• 我们仍然从贝叶斯推断开始讨论,由于是递归的,也称为贝叶斯滤波
• 当前时刻的状态分布: ,同时假设各时刻的输入、观测都是独立的
• 用贝叶斯公式分离最新的观测y(k):
• 第1项容易处理,第2项需要引入k-1时刻的状态:
• 而由于马尔可夫性,不必再引入k-1时刻之前的内容:
离散时间的递归估计
机器人学中的状态估计
 又出现了联合=条件*边缘的形式
 请读者对此保持敏感

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 13
离散时间的递归估计
• 综上,可整理出贝叶斯滤波器:
机器人学中的状态估计
好看吗?确实好看
 怎么实现呢?
 某种参数化形式来存储分布?(粒子、高斯)
 怎么计算分布的非线性变换?(闭式、蒙特卡洛)
 如果允许一定形式的近似,就会有一些经典结论
 不要忘记这个过程中使用了马尔可夫性

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 14
离散时间的递归估计
• 扩展卡尔曼滤波(Extended Kalman Filter)
• 在贝叶斯滤波基础之上,假设状态分布为高斯的:
• 同时,噪声也是高斯的:
• 我们希望推导这种系统的闭式解。在第1讲中,我们谈论过线性化方法,现在对运动方程和
观测方程进行线性化:
机器人学中的状态估计
其中:
 注意噪声也要线性化
 线性化之后带一撇

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 15
离散时间的递归估计
• 线性化之后,模型就是线性的,处理方式和之前一样
• 运动方程的结果:
• 观测方程的结果:
• 把这些代入贝叶斯滤波:
机器人学中的状态估计
 注意下方实际对应运动方程
 这个式子的结论我们先前推导过

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 16
• 我们在第1讲中介绍过高斯分布的非线性变换:
• 所以第2项应为:
• 于是只须计算高斯分布的归一化积即可
离散时间的递归估计
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 17
离散时间的递归估计
• 经过一些乏味的代数运算(tedious algebra)可
以推出EKF经典表达式(原话)
• 我们给出这里推导的思路,把具体步骤留作习题
1. 写出归一化积指数部分,它们应该是x(k)的二次型;
2. 比较x(k)二次项系数与一次项系数,得到协方差和
均值的表达式;此时你得到信息形式的EKF;
3. 定义卡尔曼增益,推导见第2讲37页,使用SMW
得到它两种不同形式;
4. 利用卡尔曼增益,改写第2步中的信息形式,整理
成经典形式的EKF
• 实际上大部分推导过程在上讲里已经介绍过了,
只需依样画葫芦即可
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 18
离散时间的递归估计
• EKF的经典形式:
• 绝大部分与KF相同
• 预测过程使用非线性模型得到先验均值;
• 更新过程使用先验均值和非线性模型得到观
测的预测值
• EKF的问题
• 并不保证在一般非线性系统中适用或收敛;
• 即使收敛时,也常常是有偏的或不一致的;
• 线性化点是估计状态的均值,但离真值有可
能较远;
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 19
• 广义高斯滤波
• 从k-1时刻的高斯先验开始:
• 通过运动模型,得到k时刻的先验:
• 校正部分,先写出联合分布,然后使用高斯推断:
• 那么条件概率为:
离散时间的递归估计
机器人学中的状态估计
 注意这里并没有给出联
合分布的计算方式
 如果考虑观测的线性化,
则y部分可以写出

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 20
离散时间的递归估计
• 然后定义卡尔曼增益:
• 就可以得到类EKF的过程
• 但是这个思路中,如果不作线性化,则 无法计算,因为y是x的非线性变换,
并不是高斯的
• 不过,如果使用线性化,则可以进一步推导
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 21
• 迭代卡尔曼滤波
• 首先对观测部分进行线性化:
• 那么k时刻状态与观测的联合分布可写为:
• 利用高斯推断,写出条件概率密度:
离散时间的递归估计
机器人学中的状态估计
其中

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 22
离散时间的递归估计
• 定义卡尔曼增益,然后写出均值与协方
差的更新式:
• 代入非线性模型:
机器人学中的状态估计
 该结论和EKF是一致的
 但是这里显式定义了线性化的工作点 ,而在
EKF中取
 事实上我们可以不断迭代,然后把上一次迭代结果
作为下一次的线性化点:
就可以得到更好的结果。这种滤波器称为迭代的
EKF(IEKF)

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 23
离散时间的递归估计
• EKF、IEKF、MAP之间的关系
• IEKF对应后验概率的极大值,事实上是一个估计;
• 而EKF只处理一次线性化,相当于只迭代一步,很难说这次迭代能走到什么程度;
• 在本课开头的双目例子中,可以得到如下仿真结果:
机器人学中的状态估计
实验结果:
 IEKF的均值是一个MAP解
 全贝叶斯估计p(x|y)、MAP解
与真实x之间是有偏的
 IEKF和MAP解优于EKF

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 24
离散时间的递归估计
• 处理非线性函数的其他方法
• 前面主要介绍了工作点处线性化方法处理非线性函数
• 实际中还其他的手段,例如蒙特卡罗法、sigma point
变换法等等
• 蒙特卡罗方法(Monte Carlo Method)
• 在非线性变换中,对输入分布大量采样,计算非线性变
换后的值,再用变换后的值构建输出分布
• 大数定律保证了当样本数量接近无穷大时,不管什么分
布和什么变换,都能得到正确的值
• 计算量随着维度指数增长,不过采样数量可以人为控制;
采样数量很大时,是最准确的方法
• 我们在双目例子中就使用了蒙特卡罗法来衡量不同估计
器的结果
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 25
离散时间的递归估计
• 线性化方法
• 线性化方法就是我们前面介绍EKF时的方法
• 具体来说,就是以x均值点为工作点,进行线
性化后得到y的分布
机器人学中的状态估计
这个实际上是非常不准确的,因为:
1. 高斯分布的非线性变换本身不再是高斯分布,
我们不知道它是什么分布,只保留了那个分
布的一、二阶矩
2. 非线性变换的线性化本身存在误差
3. 线性化点理论上是x均值,但实际当中是x均
值的估计值,它也可能是个错误的值
4. y均值=g(x均值)是成问题的
 如果函数是近似线性的,那么线性化效果不错
 但如果函数是高度非线性的,那么很难说单次
线性化会怎么样

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 26
• Sigma Point变换(SP变换,或无迹变换)
• 是线性化方法和蒙特卡尔方法的折中
• 核心思想:选定输入分布的几个点(Sigma Point),计算这几个点的非线性变换,用它的结果
构建输出分布
• 最简单的一维SP如下所示:
离散时间的递归估计
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 27
离散时间的递归估计
• 高维(L维)高斯分布的sigma point(共2L+1个):
• 这些样本点满足:
机器人学中的状态估计
其中:
 其中κ是一个自定义常数,
 col表示取L的第i列
 习题:请验证此式

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 28
离散时间的递归估计
• 对Sigma Point进行非线性变换,得到:
• 用y的结果构建输出高斯分布:
• Sigma Point的好处:
• 不用计算线性化雅可比矩阵;
• 仅使用了标准矩阵加法乘法和Cholesky分解;
• 对非线性函数的要求很少(不要求光滑和可微)
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 29
• 下面通过例子来比较各方法的优劣
• 输入: ,非线性变换:
• 蒙特卡罗方法(闭式的):
• 采样点:
• 非线性变换:
• 它的均值和方差:
离散时间的递归估计
机器人学中的状态估计
 众所周知,输出分布的实际学名
是卡方分布
 如果近似为高斯分布,那么仅取
其一二阶矩即可(图像上来看其
实并不像)
 高斯分布的三、四阶矩可以当作
结论来记,如果想自己推的话,
参考教材第2章Isserlis定理(本
课程略去)

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 30
离散时间的递归估计
• 线性化方法:
• 线性化后的期望与方差:
• 对比上一页蒙特卡罗法,可见均值是有偏的,而且方差过小了(Overconfident)
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 31
离散时间的递归估计
• Sigma point变换:
• 选取3个sigma point:
• 代入非线性变换:
• 输出分布:
机器人学中的状态估计
 取κ=2时,得到真实的均值和方差

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 32
离散时间的递归估计
• 三种方法的结果对比:
机器人学中的状态估计
 精确变换并不是高斯的
 蒙特卡罗(闭式)可看成最优近似
 Sigma-point在κ=2时与蒙特卡罗法相同
 线性化的均值和方差都有少许差异,均值
有偏,方差较小(更瘦)

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 33
离散时间的递归估计
• 粒子滤波
• 粒子滤波是唯一一种可以处理NLNG系统的实用技术
• 而且特别简单
• 粒子滤波算法流程
1. 采样:从先验与运动噪声中采样M个样本:
2. 使用运动方程得到预测分布:
机器人学中的状态估计
3. 使用观测方程进行校正
(a) 为每个粒子计算权重:
(b) 对粒子进行重要性重采样(Sample importance
resampling),具体方法见下一页

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 34
离散时间的递归估计
• 粒子滤波的算法流程图示
• 注解:
• 需要粒子数量和问题维度有关(三自由度定
位使用几百个粒子即可),随维度指数增长
• 粒子数量也可动态设置
• 重采样可以每隔一段时间做一次
机器人学中的状态估计
Madow的重采样算法[36](轮盘赌):
• 设粒子具有归一化的权重: ,那么按照权重建立[0,1]上的小区间:
• 在[0,1)上取均匀分布随机数,把区间内的样本作为重采样样本;

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 35
离散时间的递归估计
• SPKF(UKF) 无迹卡尔曼滤波
• 将sigma point变换应用到卡尔曼的运动和观测模型中
• 预测部分:先把状态和运动噪声放在一起写成联合形式,设其维度为L:
• 取Sigma point,然后代入运动模型:
机器人学中的状态估计
其中:
代入运动模型后:
得到预测的先验:

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 36
离散时间的递归估计
• SPKF校正步骤:
1. 把预测和观测噪声写在一起:
2. Sigma Point变换:
3. 构建后验分布:
机器人学中的状态估计
代入观测方程:
SPKF的优势:
 完全不需要求导
 甚至不需要运动和观测方程的解析形
式,视为黑盒模型
 如同IEKF之于EKF一样,SPKF也可以
有迭代版本ISPKF,本课程略去

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 37
离散时间的递归估计
• SPKF与MAP
• 我们在之前的双目视差问题里验证SPKF的解与其他解的问题
• SPKF中取kappa=2
机器人学中的状态估计
结论:
 单次SPKF和EKF差不多,与MAP
无明显关系
 迭代的ISPKF和真实均值更接近;
本实验中可以合理地认为ISPKF收敛
于真实后验均值;而MAP解收敛于模

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 38
离散时间的递归估计
• 本小节几种滤波器之间的关系
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 39
第3讲 非线性高斯系统的状态估计问题
• 引言
• 离散时间的递归估计
• 离散时间的批量估计
• 连续时间的批量估计
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 40
离散时间的批量估计
• 我们已经介绍了许多递归形式的滤波器,但是它们都蕴含了马尔可夫假设
• 现在我们来考察批量形式下的情况
• 从上一讲内容中,我们已经知道批量解可以等价于最小二乘问题
• 定义优化变量、优化目标函数为:
机器人学中的状态估计
优化变量
运动与观测的误差
误差的马氏范数
整体优化目标

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 41
离散时间的批量估计
• 整理其矩阵形式:
• 那么目标函数简单写为:
• 这是一个无约束最小二乘问题,可以通过通用的牛顿法、高斯牛顿法来求解
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 42
• 牛顿法
• 不断迭代并线性化,向着最优解前进;线性化:
• 令线性化函数对delta x导数为零,来求得最优delta x:
• 然后不断迭代:
离散时间的批量估计
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 43
离散时间的批量估计
• Gauss-Newton法与Levernberg-Marquardt方法
• 基于牛顿法的改进,更为实用
• 由于在VSLAM课程和VIO课程里均已详细介绍过,且有编程实现,此处省略;
• 不懂的同学可以参考这两个课程的课件或者状态估计教材
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 44
离散时间的批量估计
• 回到批量估计的问题定义处:
• 批量问题的误差定义与线性化:
• 定义噪声为:
• 那么整个问题可写成矩阵形式:
机器人学中的状态估计
雅可比矩阵:
Gauss-Newton的线性方程:
于是得到批量MAP的解法

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 45
离散时间的批量估计
• 贝叶斯推断
• 假设整条轨迹有初值 ,我们在这个点上线性化运动模型:
• 通过一些数学手段,写成提升形式:
• 运动方程的提升形式为:
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 46
离散时间的批量估计
• 那么,在初值已知的情况下,先验的均值和协方差为:
• 于是先验记为:
• 观测模型: 提升形式:
• 那么联合分布:
机器人学中的状态估计
其中

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 47
离散时间的批量估计
• 利用高斯推断可得:
• 使用SMW重新组织方程:
• 代入先验部分:
• 定义统一的矩阵:
• 那么批量解:
机器人学中的状态估计
其中:
 贝叶斯推断和MAP基本是一样的,
不过显式给出了协方差的估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 48
离散时间的批量估计
• 讨论
• 相比于MAP,EKF的问题主要有
两个:没有迭代过程,依赖马尔
可夫假设
• EKF基本上和单次MAP迭代一样
(实际上稍微优于单次迭代)
• 相比于各种针对EKF的改进,实
际当中马尔可夫性是一个更本质
的约束
• 也有Sliding Window Filter这种
介于批量和递归之间的滤波方法
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 49
离散时间的批量估计
• 本节课省略的内容
• 高斯-牛顿法和Leverberg-Marquardt法的推导
• 最大似然估计(ML)
• 连续时间的估计问题
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/24 50
习题
1. 完成PPT第17页的推导
2. 验证27页下方式子
3. 课后习题1
机器人学中的状态估计

<!-- course-full-migration:phyai:09-机器人学中的状态估计-5f116f93 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 09-机器人学中的状态估计 · 第4讲偏差、匹配和外点

State Estimation for Robotics: a Matrix Lie Group Approach
机器人学中的状态估计
Timothy Barfoot 著 高翔,谢晓佳等 译
Slides by Xiang Gao
2020年春
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/30 2
第4讲 偏差、匹配和外点
• 输入和测量的偏差
• 数据关联
• 外点
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/30 3
第4讲 偏差、匹配和外点
• 输入和测量的偏差
• 数据关联
• 外点
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/30 4
输入和测量的偏差
• 在上两节课我们讨论了LG系统与NLNG系统中的状态估计问题
• 实际问题与理论问题还存在各种可能的偏差:
• 实际噪声并不是零均值高斯噪声
• 实际当中可能存在错误观测
• 观测数据还存在匹配问题(数据关联)
• 这些都可能导致状态估计与实际相差甚远
• 本节课主要讨论这几类问题的处理方式
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/30 5
其中 是输入与观测量的偏差,w和n仍为白噪声
• 首先考虑LG系统下,运动和观测存在偏差的情况。系统方程为:
• 在LG系统中,我们使用卡尔曼滤波器获得状态估计:
机器人学中的状态估计
定义误差:
写出误差动态过程:
输入和测量的偏差

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/30 6
• 相比于LG系统,有偏情况下多出一项和偏差相关的项:
• 但是在有偏差存在时,误差会逐渐累积,不妨看k=1时刻:
机器人学中的状态估计
在白噪声时,卡尔曼滤波是无偏的,意味着:
输入和测量的偏差

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/30 7
• 方差部分:
机器人学中的状态估计
方差部分是过于确信的(overconfident)
输入和测量的偏差

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/30 8
• 如果已知偏差的具体值,那么显然可以直接进行修正:
• 当然这样问题也就不存在了
• 实际情况中,我们可以一边估计状态,一边估计其偏差
• 例子:GPS信号与高精地图中通常存在固定偏差,偏差值和地区相关
• 例子:IMU读取通常存在固定偏差
机器人学中的状态估计
输入和测量的偏差

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/30 9
• 1. 考虑未知的输入偏差
• 我们增广系统状态,把输入偏差考虑进来:
• 并假设偏差随时间游走:
• 那么增广的运动模型和观测模型变为:
• 那么可以继续使用卡尔曼滤波器的方式进行状态估计
机器人学中的状态估计
其中:
输入和测量的偏差

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/30 10
• 来考察上述LG系统的能观性,能观性矩阵为:
• 若要状态估计问题存在唯一最优解,则要求:
• 但是在偏差存在的情况下,这一般是不成立的
• 下面举两个具体的例子
机器人学中的状态估计
输入和测量的偏差

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/30 11
• 例1:水平运动的小车:状态变量为位移与速度,观测变量为位移,输入为加速度
• 对于原系统和增广系统,其能观性矩阵分别为:
• 这种系统在有偏差时依然是能观的
机器人学中的状态估计
输入和测量的偏差

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/30 12
• 例2:上述系统中,既能控制速度,也能控制加速度:
• 原系统是能观的,但增广系统却是不能观的:
机器人学中的状态估计
也即无法根据输入和观测唯一地推测系统状态
输入和测量的偏差

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/30 13
• 2. 考虑未知的测量偏差
• 同样假设偏差为随机游走:
• 增广后系统运动模型和观测模型变为:
机器人学中的状态估计
其中:
输入和测量的偏差

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/30 14
• 继续来看前面的例子,此时我们认为观测量存在偏差:
• 车辆一直测量某个事先未知的路标,也就是我们所谓的SLAM问题
• 原问题和增广问题的能观性矩阵为:
• 所以此问题也不是能观的。直观上,同时移动小车与路标时,测量值不变。
机器人学中的状态估计
输入和测量的偏差

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/30 15
• 偏差问题的讨论:
• 无论是运动还是测量方程,都可以把偏差引入到状态中,形成增广的状态估计问题;
• (大)部分情况下,引入偏差后的问题是不完全能观的;
• 对于不完全能观的情况,对应的批量估计:
左侧的矩阵存在零空间,使得它不能直接求逆(但可以求广义逆)
• 我们可以引入偏差量的初始估计,并在求解过程中保持零空间不变,来计算这种情况下的状态估计;
机器人学中的状态估计
输入和测量的偏差

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/30 16
• 输入和测量的偏差
• 数据关联
• 外点
机器人学中的状态估计
第4讲 偏差、匹配和外点

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/30 17
• 数据关联问题实际当中非常普遍,有些非常容易,有些非常困难
• 例:GPS卫星定位需要接收自身与卫星之间的距离;而卫星是人为编码的,所以很容易确定目前的距
离信息是相对于哪一颗卫星;
• 例:星敏感器测量自身观测到各星星的位置,与星表相比较,确定自身的姿态;然而,星表与观测数
据之间的关联问题难以确定;
• 数据关联问题通常认为在状态估计外部解决,即估计状态时已经知道数据关联信息
• 例如,VSLAM中通过特征点的描述信息来确定特征点与路标的对应关系;
• 也有一些估计器,一边计算状态,一边求解数据关联问题
• 例如,直接法的VSLAM、激光SLAM中的ICP,等等
• 在星敏感器的例子中,常见的做法是利用数据的内部特性(各星之间的距离和夹角)来确定数据关联
• 本课程不展开各种问题中数据关联问题的讨论;
机器人学中的状态估计
数据关联

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/30 18
• 输入和测量的偏差
• 数据关联
• 外点
机器人学中的状态估计
第4讲 偏差、匹配和外点

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/30 19
• 外点:测量信息当中的错误值
• 例如:GPS信号的多路径效应,此时GPS接
收器会以高置信度返回一个错误位置信息
• 从正常的噪声模型看来,外点是非常不可能
产生的数据
• 一维高斯分布中,3倍标准差以内的数据占
99.7%,通常认为大于3倍标准差的数据为外
点;
• 实践当中也有一些广泛使用的处理外点方法,
下面我们重点介绍两种:RANSAC和M估计
机器人学中的状态估计
实际案例:
红色(估计轨迹)
蓝色(GPS轨迹)
外点

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/30 20
• RANSAC(Random Sample Consensus),随机采样一致性
• 我们假设数据是由外点(outlier)和内点(inlier)混合的,内点符合预设的模型,而外点不符合
机器人学中的状态估计
RANSAC算法:
1. 随机选择(最小)子集,假设它们为内点
2. 利用这些内点拟合出模型参数
3. 判断剩余的数据是否符合拟合模型,若内点太少
,则放弃,回到1;
4. 根据3判断的内点,重新计算模型参数
5. 根据4计算的参数,重新判断内外点,直到收敛
;
外点

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/30 21
• RANSAC的性能如何?
• 设我们最小需要n个内点来计算模型参数,每个点为内点的概率为w,那么,当计算了k次
RANSAC后,我们有概率p选到一个全部为内点的子集。显然有:
• 那么k与p的关系为:
• RANSAC的思想是非常简洁有效的,我们设计算法时可以参照RANSAC的思路
机器人学中的状态估计
 k次(至少有一个外点的概率)
外点

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/30 22
其中 为权重值,
• M估计:修改二次函数的形状
• 前面提到的MAP目标函数的形式为:
• 现在,用更一般的形式表达它:
• 我们可以自由选择代价函数的形式,例如:
• 此类函数称为鲁棒代价函数(robust cost
functions),除上述的两种之外还有很多
• 相比二次函数,它们在误差较大时增长明显变慢
机器人学中的状态估计
外点

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/30 23
• 鲁棒函数对自变量的导数:
• 代入之,得:
• 而原问题的导数为:
• 故鲁棒函数可看成对协方差进行了修改,由固定的W变成了可变的Y
机器人学中的状态估计
其中:
其中:
外点

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/30 24
• 在最小二乘的迭代过程中,可以使用当前的工作点计算Y:
• 这种做法也称为迭代重加权最小二乘(Iteratively Reweighted Least Squares, IRLS)
• 此类方法实际上把目标函数变为了:
• 不过这个函数的极值点与原问题在同一点,所以不影响求解
机器人学中的状态估计
外点

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/30 25
• 协方差估计
• 有时候我们无法十分确定协方差矩阵W
• 那么可以选择同时估计状态与协方差:
• 假设协方差矩阵服务逆维希特分布(inverse-Wishart distribution):
• 该分布使用参数 和 描述概率分布:
• 其中 为多变量Gamma函数
机器人学中的状态估计
这种做法称为自适应估计(Adaptive Estimation)
 不用害怕这里的分布形式,
因为MAP取对数之后和前
面的系数项无关,可舍掉
外点

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/30 26
• 同时估计状态与协方差:
• 目标函数变为:
• 此时,问题与x和M都相关,但我们先固定x,计算最优的M,求上式关于M逆的导数,得:
• 该式表明,最优方差是先验基础上增加一个和残差相关的项
• 把它代入目标函数中,目标函数变为:
机器人学中的状态估计
其中:
令其为零,得:
该式等价于IRLS中,以ψ作为先验的情况
外点

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/30 27
• 于是,IRLS在这种特定的情况下等效于M估计
• 所以IRLS是一种更普遍的方法,而不是状况不好时的补救方案
• 实际当中,IRLS也比较实用,不引入额外的假设
机器人学中的状态估计
外点

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/30 28
• 现实问题与理论问题是不一样的
• 现实问题中输入与观测不一定只带有白噪声,可能含有偏差;
• 现实问题存在数据关联问题,也存在异常值
• 有时候噪声的协方差也是不确定的
• 本节课的结论
• 可以把偏差引入到增广状态中,但系统不一定是能观的;
• 我们通常都需要单独处理外点,使得系统变得鲁棒;
• 外点的处理方式有RASNAC、M估计(鲁棒估计)、IRLS、自适应估计,等等
机器人学中的状态估计
小结

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/30 29
• 课后习题1,2,3
机器人学中的状态估计
作业

<!-- course-full-migration:phyai:09-机器人学中的状态估计-a230a746 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 09-机器人学中的状态估计 · 第5讲三维几何学基础

State Estimation for Robotics: a Matrix Lie Group Approach
机器人学中的状态估计
Timothy Barfoot 著 高翔,谢晓佳等 译
Slides by Xiang Gao
2020年春
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/15 2
第5讲 三维几何学基础
• 向量和参考系
• 旋转
• 姿态
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/15 3
注意
• 本章的几个注意点:
• 注意区别向量的变换关系与坐标的变换关系
• 向量变换关系告诉我们向量之间的运算,而坐标变换关系则真正告诉我们数值上的计算
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/15 4
第5讲 三维几何学基础
• 向量和参考系
• 旋转
• 姿态
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/15 5
向量和参考系
• 本章和下章将重点介绍三维空间的各种性质,内容比较丰富
• 本章介绍三维空间,下章介绍三维空间上的李群李代数
• 在考虑实际的车辆或机器人问题时,通常会定义固定在世界上、车辆上的参考系,以及各参
考系之间的关系
机器人学中的状态估计
术语:
• 姿态(pose):六自由度
• 姿态包含位置(position)和朝向(orientation)
• 位置和朝向各有三个自由度
• 有些地方,把朝向称为“姿态”,而把这里的“姿态”称为“位姿”
• 但这只是翻译习惯的问题,这里我们统一把6自由度的称为“姿态”

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/15 6
• 3D空间中,一个参考系由三个单位正交的空间向量组成
• 空间向量的符号是下方加一个箭头,如:
• 坐标系由斜体符号带下箭头组成,如: ,这个称为“矢阵”(vectrix)
• 于是向量 可以在这个参考系下表出
• 左侧的 是这个向量的坐标,它是有具体取值的
• 通常写成列的形式:
注意:
1. 空间向量只是一个符号,指代这样一个有长度有
方向的东西,本身不带有“坐标”的概念,所以
请不要把它和几个数值联系起来
2. 向量本身可以取长度,计算夹角、内外积,这些
计算结果是有效的数值
• 参考系
向量和参考系
机器人学中的状态估计
同样注意矢阵没有数值!虽
然它的运算与矩阵相似,但
不是通常意义上的矩阵!
请务必区别空间向量与平时
使用的数学向量!

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/15 7
向量和参考系
• 向量之间可以计算点积,考虑两个向量:
• 其内积为:
机器人学中的状态估计
中间部分有单位正交性:
于是:
 该式给出了内积结果与坐标数值之间的联系
 但是内积也可以通过向量本身的长度和夹角来确
定,不需要指定坐标系

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/15 8
向量和参考系
• 叉积:
机器人学中的状态估计
• 叉积的结果是一个向量,它的坐标是倒数
第二行右侧项
• 我们把反对称算子写出来:
• 可以把它看成叉积算子或反对称算子
• 容易验证:

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/15 9
第5讲 三维几何学基础
• 向量和参考系
• 旋转
• 姿态
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/15 10
旋转
• 考虑两个系:1系和2系;某一个向量 在两个系里分别表示为:
机器人学中的状态估计
这里的C21称为旋转矩阵/方向余弦矩阵,可以用于进行坐标的转换

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/15 11
旋转
• 旋转矩阵的性质:
• 旋转矩阵的逆矩阵与转置相同: 因此它是正交矩阵(orthonormal matrix)
• 绕三个方向上旋转:
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/15 12
旋转
• 其他旋转表达形式
• 旋转矩阵是9参数3自由度的,因此必须带有约束(正交且行列式为1)
• 多于3个参数的表达式,必然有额外约束;只有3个参数的表达式,必然存在奇异点。
• 欧拉角
• 用一系列绕主轴的旋转之序列来分解某个旋转,例如3-1-3的欧拉角:
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/15 13
旋转
• 其他例子的欧拉角:1-2-3(翻滚-俯仰-偏航)
机器人学中的状态估计
所有欧拉角都有奇异点,RPY中P=90度时:
可见Roll和Yaw描述了同样的运动,此时,给
定某个姿态时,计算出来的欧拉角不是唯一的
(Roll和Yaw可以任意取值,只要和不变)

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/15 14
• RPY中,如果旋转角度很小:
• 那么cos约等于1,sin约等于一次项,两个sin可忽略:
旋转
机器人学中的状态估计
这时把:
称为旋转向量(rotation vector)

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/15 15
旋转
• 欧拉旋转定理:刚体在三维空间的一般运动可分解为刚体上方某一点的平移,以及绕此点
旋转轴的转动
• 我们把旋转轴定义为 ,角度定义为 ,那么旋转矩阵可表为:
• 该式即罗德里格斯公式。
• 如果把转轴和角度写为:
• 那么也可以用参数ε,η来表示旋转,这种表示称为欧拉参数(Euler parameters)
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/15 16
旋转
• 四元数
• 四元数使用扩展的复数来表达旋转,3D旋转可以用单位四元数表达
• 由于四元数在各种教材中都有涉及,本课程不展开四元数的详细性质,重点放在后面运动学和动力学上
• 本书使用的四元数:
• 定义两个算子:
机器人学中的状态估计
可以把四元数表为旋转矩阵:
虚部,3x1向量
实部,1维标量

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/15 17
旋转
• Gibbs向量(略)
• 以上谈了各种旋转的表达方式,但这是不够的
• 我们更关心它的运动特性和状态估计特性
• 下面来介绍运动学
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/15 18
运动学
• 设参考系F2正在绕F1旋转,它的旋转角速度是一个向量,记作 ,反过来的记作
机器人学中的状态估计
聪明的小读者会问:角速度是什么?为什么它是个向量呢?
• 旋转是由转轴和速度刻画的;
• 把转轴定义成方向,速度大小定义为长度,就得到了角速度向量;
• 由于转轴和速度都是可变的,所以我们现在谈论的是瞬时转轴;
• 同样,在没有定义参考系时,没法谈论这个向量的坐标或数值

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/15 19
运动学
• 向量随时间发生变化
• 从其中一个系里看来,另一个系的三个轴在不断地运动,因此可以谈论
向量时间导数(vector time derivate)
• 向量时间导数仍然是向量,但是在不同系里是不一样的。例如:1系的三
个轴在1系里是不动的,但在2系里看来是动的。所以,用不同的符号来
表达导数在哪个系里取:
• 2系的三个轴在1系看来,以 的角速度转动:
• 等价地写成:
机器人学中的状态估计
注意这里依然没涉及数值
请区分向量时间导数与坐标的时间导数
不是说坐标不一样,
而是向量本身不一样
黑点表示在1系中取导数,白点在2系中
显然自身三个轴在自身看来不动;

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/15 20
运动学
• 对于某个向量 ,它的表达式为:
• 对该式求时间导数,导数运算法则仍然成立:
• 对橙色框取2系的时间导数(白点):
• 也可以对橙框取1系的时间导数(黑点):
机器人学中的状态估计
为零
坐标对时间导数是数值的,取黑白点都是一样的
这两个结论是平凡的,显然
在自己的系下,坐标轴不动,
变化的只有坐标
这个结论是有意义,揭示了黑白点(速度向量)
之间的转换关系
只乘r1的坐标导数
 注意 r 本身是在变的

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/15 21
运动学
• 对角速度取坐标:
• 那么可写出坐标之间的变换关系:
• 利用旋转矩阵C12,将其统一到1系的坐标:
机器人学中的状态估计
该式完全是坐标变换关系

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/15 22
运动学
• 速度
• 速度即位移的时间导数,它也是一个向量,而且在两个系中看起来不同
• 再求一次1系的时间导数,可得到加速度向量的变换关系:
机器人学中的状态估计
同样,不是说速度这个向量在两个系中坐标不同,
而是说,两个系中速度向量本来就不是同一个
代入坐标:
于是得:
2系加速度
科式加速度
角加速度
向心加速度

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/15 23
运动学
• 角速度与旋转矩阵的关系
• 旋转矩阵刻画两个参考系之间的变换:
• 两侧取1系的时间导数:
• 代入角速度表达式:
• 代入角速度坐标:
• 内部为零,于是:
• 因此,角速度给出了旋转矩阵在时间上的微分关系。该式称为泊松公式(Poisson’s Equation)。
• 欧拉角序列的运动学(略)
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/15 24
第5讲 三维几何学基础
• 向量和参考系
• 旋转
• 姿态
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/15 25
姿态
• 下面我们把平移也考虑进来:
机器人学中的状态估计
平移部分的向量关系:
取 I 系作为参考系,那么坐标关系为:
如果 P 固定在载具上,那么利用载具系的旋转矩阵,可写为:
那么载具的姿态(或位姿)记为:
注意实际取Cvi或riv都是可以的

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/15 26
姿态
• 有了平移之后,加进旋转矩阵,将其扩充为变换矩阵:
• 变换矩阵在使用时,需要对3D点坐标末尾增加一个1,使之成为齐次坐标:
• 齐次坐标在计算机视觉中很有用,不过状态估计中不必展开讨论
• 不需要齐次坐标时,把最后的1去掉即可。
• 有了齐次坐标,变换矩阵就可以累乘:
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/15 27
姿态
• 例子:2D车辆
• 世界参考系为I系,车辆系为V系;
• 车辆的位置表达为I到V的向量在I系下取坐标:
• 而方向可以取I到V的旋转矩阵或其逆:
• 那么用于表示车辆姿态的变换矩阵可以取:
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/15 28
姿态
• Frenet标架(略)
• 传感器模型
• 传感器安装于载具上,有自己的参考系
• 传感器系到载具系的相对姿态称为外参:
• 传感器自身还有测量模型,构成观测方程
• 各种相机模型请参考VSLAM相关课程
• IMU传感器参见VIO课程
• 激光点云模型参见激光课程
• 本课程不作展开
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/15 29
习题
• 课后习题1,2,3,4.
机器人学中的状态估计

<!-- course-full-migration:phyai:09-机器人学中的状态估计-60ef1d85 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 09-机器人学中的状态估计 · 第6讲矩阵李群-gyr-2020.4.25

State Estimation for Robotics: a Matrix Lie Group Approach
机器人学中的状态估计
Timothy Barfoot 著 高翔,谢晓佳等 译
Slides by Xiang Gao
2020年春
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 2
第6讲 矩阵李群
• 几何学
• 运动学
• 概率与统计
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 3
内容回顾
• 上节课介绍了
• 三维空间中旋转与姿态的表达方法
• 对应的运动学
• 本节课的内容
• 三维空间对应的李群李代数
• 运动学、动力学
• 李群李代数上的概率与统计
机器人学中的状态估计
注意点:
• 与十四讲循序渐进的介绍方式不同,在本书中你会看到很
多“空降”的概念,初学者可能摸不着头脑
• 例如李代数会直接给出定义而不介绍其背景,伴随也会直
接给出定义而没有物理背景
• 我会在课程中稍加补充,但还是请读者习惯这种说话方式
• 本节课重点内容放在1,3部分,第2部分实用性较弱,我会
酌情略去一些内容
• 对于复杂的公式,理解其结论和意义即可

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 4
第6讲 矩阵李群
• 几何学
• 运动学
• 概率与统计
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 5
几何学
• 3D旋转矩阵构成了特殊正交群(special orthogonal group):
• 正交且行列式为1的矩阵称为旋转矩阵,为-1的通常称为反射旋转(rotary reflection)
• 由于SO(3)没有良好定义的加法,它不构成向量空间,只能关于乘法成群
• 同理,姿态的变换矩阵构成特殊欧氏群(special Euclidean group)
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 6
几何学
• 群:一个集合和二元运算组成,集合和
运算满足下列关系:
1. 封闭性
2. 结合律
3. 存在幺元
4. 存在逆
• 李群:是群的同时也是一个微分流形
(differential manifold)
• 流形:局部看起来很像R^n的结构
• 矩阵李群:元素为矩阵,运算为矩阵乘
法的李群
• SO(3)和SE(3)都为矩阵李群
机器人学中的状态估计
SE(3)的逆元素:

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 7
几何学
• 李代数:由数域 、向量空间 和二元运算[,]组成。
• 若满足以下性质,则称它们构成李代数:
• 李代数是一个向量空间,也是李群幺元处的切空间。
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 8
几何学
• SO(3)的李代数: SE(3)的李代数:
机器人学中的状态估计
因为反对称算符是一一映射,也可以
把so(3)看成R^3和叉乘运算
上尖尖的定义需要重载:
李括号的定义:

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 9
几何学
• SE(3)上的李括号:
• 其中上弯弯的计算定义为:
• 同样这是一个一一映射的运算符,我们可以把R^6与上弯弯运算看成se(3)
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 10
• 指数映射:
• 指数映射把李代数元素映射到李群
• 通常的矩阵指数映射与对数映射:
• 对于SO(3):
• so(3)到SO(3)的指数映射显然是一个满射
几何学
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 11
几何学
• SO(3)指数映射的具体计算:
• 该式表明只要有一个φ就可以计算对应的C,且任意多转360度的整数倍,会得到同样的C
• 也表明so(3)实际就是旋转向量,其转换公式即为罗德里格斯公式
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 12
几何学
• SO(3)的对数运算:
• 可以分别定义so(3)向量的转轴与转角为:a与
• 对于转轴有: ,因此转轴是特征值1对应的特征向量
• 对于转角,对罗德里格斯公式两侧取逆:
• 解方程得:
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 13
几何学
• 例子:固定在第2个轴上的旋转
• I系经过旋转之后得到V系
• I系第1个基向量,原生坐标为(1,0,0),
旋转之后得到:
• 在角度很小时,近似于
• 这个位于so(3)上的向量正切于这个圆
机器人学中的状态估计
cosθvi, sinθvi, 0
1, θvi, 0

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 14
几何学
• SE(3)上的指数映射与对数映射:
• 指数映射的计算:
机器人学中的状态估计
其中:
J的定义后面还要用到
这也说明了se(3)上的平移只能称为“平移部
分”,它离SE(3)的平移还相差一个J

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 15
几何学
• 对数映射:
• SO(3)部分参照SO(3)的对数映射
• 平移部分:
• 李代数各个分量的改变会影响到李
群的表达
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 16
• 关于J
• J称为SO(3)的左雅可比,定义式为:
• 对这个级数展开,可得
• (VSLAM课程习题中证明过)
• 而它与自己转置乘积则为:
• 对于不为零的x:
几何学
机器人学中的状态估计
角度接近零或2π整数倍时,J逆不存在
其中:
 所以它总是正定的,且在phi趋
于零时趋于单位阵
 在最小二乘中经常出现这种形式

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 17
几何学
• J与C的关系:
• 另一方面:
机器人学中的状态估计
因此:
因此:
但此式并不能用于计算J,因为phi的
反对称是不可逆的

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 18
• 伴随(Adjoint)
• 我们可以从一个SE(3)矩阵定义它的伴随矩阵:
• 伴随矩阵的集合记为:
• 它也是一个李群。下面来看它的封闭性和可逆性。
几何学
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 19
几何学
• Ad(SE(3))的封闭性:
机器人学中的状态估计
第二行至第三行需要:
然后使用:
合并之
它的简单证明:
1. 对于叉乘有:
2. 对于任意矢量u,有:
3. 于是上式成立
Ca × Cb = C a × b
Cv × u = Cv × CCTu = C v × CTu = Cv∧CTu
C1r2 ∧C2 + r1 ∧C1C2 = C1r2 ∧C1 TC1C2 + r1 ∧C1C2

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 20
几何学
• Ad(SE(3))的逆元素:
• 其他几个性质与矩阵乘法相似,略过
• 于是Ad(SE(3))也是一个李群
机器人学中的状态估计
这里一样用了“先补逆再吃掉”的技巧

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 21
几何学
• 对于李代数se(3),也可以定义其伴随。对于 ,其伴随为:
• 可证明ad(se(3))也是李代数:
机器人学中的状态估计
上弯弯运算定义为:
李括号的计算:

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 22
几何学
• Ad(SE(3))与ad(se(3))上也存在指数与对数映射,我们稍后讨论:
• 同时,SE(3), se(3), Ad(SE(3)), ad(se(3))四者之间存在联系:
机器人学中的状态估计
问题:先求伴随和先求指数的含义一样吗?
即是否有:
下面给出证明

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 23
几何学
• 从右侧出发:
• 整理可得:
• 对于左侧:
• 即要证:
机器人学中的状态估计
 不是非常显然,但是可以归纳得出
 含义:对于固定阶次的项(例如n+m+1=3的),
出现rho左边0次,右边2次;左边1次,右边1次;
左边2次,右边0次,依此类推
目标:

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 24
几何学
• 根据J与C的关系,有:
机器人学中的状态估计
 ,见PPT17页
 括号中部分:
 它“可以证明”(但书中未给出),实际证
明也比较麻烦
 于是得到
目标:

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 25
几何学
• Baker-Campbell-Hausdorff公式
• BCH公式用于处理两个矩阵指数乘积之对数:
• 其中:
• 且方括号是李括号,若[A,B]=0,那么:
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 26
几何学
• 完整的BCH是个很长的式子,可以观察它前几项:
机器人学中的状态估计
或者还可以只保留A或B的线性项:
其中Bn是伯努利数:

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 27
几何学
• BCH公式可以用于处理SO(3)和SE(3)上的李群李代数关系
• SO(3):
• 若其中一个为小量,那么可使用线性近似后的BCH,得到:
• 其中:
机器人学中的状态估计
称为左/右雅可比

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 28
几何学
• 这里的左/右雅可比是我们之前见过的(这个妹妹我之前见过的)
机器人学中的状态估计
左与右的关系:

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 29
几何学
• SE(3)和Ad(SE(3)):我们直接给出线性化下表达式
机器人学中的状态估计
其中:
 Q矩阵的形式虽然复杂,但写在
程序里的话,也只是一个函数

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 30
几何学
• SE3左右雅可比之关系:
• 花体雅可比之逆也不必直接计算,可以通过:
• 算得
• 最后,使用左或右完全由领域习惯决定。本书以左雅可比作为代表。
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 31
几何学
• 距离、体积与积分
• 可以利用李群李代数之间的关系来定义这些常见的概念
• 旋转之间的距离:
• 如果要评估旋转估计的大小,直接取范数即可:
机器人学中的状态估计
称为左差和右差,其结果在向量空间上

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 32
几何学
• 旋转的微积分
• 由于李代数是向量,于是可以在李代数上加一个小量,得到新的旋转:
• 新的旋转与之前的差为(左右均可):
• 而: 这说明使用左或右并无影响
• 所以: 关于旋转的积分也可以用李代数替换:
机器人学中的状态估计
于是:

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 33
几何学
• SE(3)上的距离:
• 积分变量代换关系:
机器人学中的状态估计
大小:

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 34
几何学
• 插值
• 向量空间上可以使用线性插值:
• 而在李群上可重新定义为:
• 如果把C1看成参考系(C1=1),那么插值的过程等于:
• 相当于以恒定角速度从C1转到C2
• 类似的,SE(3)上的插值也可以定义为:
机器人学中的状态估计
实际上是:

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 35
几何学
• 微积分和优化
• SO(3):考虑旋转后的点对旋转量的导数: 其中:
• 按照定义:
机器人学中的状态估计
其中每一维中的指数部分:
代回分子:
拼在一起:
如果在外面套一个代价函数,那么求导也只需使用
链式法则:

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 36
几何学
• 另外一种求导方式:寻找C上的一个优化步长(扰动)
• 求Cv关于这个扰动的变化率:
• 叠在一起:
• 在很多优化过程中,我们在每步迭代中计算这个扰动,使得整
体误差变小
• 因此,雅可比也重新定义为针对这个扰动的变化率
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 37
几何学
• SE(3):导数模型 其中ʘ是4x1向量到4x4矩阵算符:
• 若使用扰动模型,那么扰动为:
• 对扰动量的导数为:
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 38
几何学
• 于是,针对带有旋转、位姿变量的优化问题,就可以使用扰动策略
• 扰动策略的优点在于:
• 以无奇异的形式存储旋转和姿态;
• 每次优化都是无约束的;
• 所有的操作都以矩阵形式写出,而不像欧拉角那样拆成一个个的变量,然后带有大量的正/余弦函数
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 39
几何学
• SO(3)性质总览
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 40
几何学
• SE(3)性质总览
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 41
第6讲 矩阵李群
• 几何学
• 运动学
• 概率与统计
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 42
运动学
• 前面我们介绍了几何学的结构,下面我们来关心一下运动学
• SO(3)上,旋转矩阵与角速度的关系由泊松方程刻画:
• 而旋转矩阵C有对应的李代数,那么也可以考虑李代数的时间导数:
• 右侧乘C逆,得:
• 这显示了李代数导数与李群之间的关系:
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 43
运动学
• 积分
• 并不能直接用来积分,因为积出来的结果不一定满足旋转矩阵约束
• 我们可以假设一小段时间内角速度为常数,那么:
• 该式可用于小区间的数值积分
机器人学中的状态估计
可以看成常微分方程,它的解为:

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 44
• SO(3)的投影
• 由于数值误差,我们往往需要把一个带有误差的矩阵投回SO(3)
• 即寻找 ,使得R近似于约定的C;该问题可构建为优化问题:
• 此问题的解为: 它可以用于对误差矩阵进行“归一化”
• 过程部分略去,可以参见书本第224页
运动学
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 45
运动学
• SE(3)运动学:
• 可以把线、角速度写在一起成为广义速度: ,那么运动学可以写得更简单:
• 同SO(3),SE(3)的李代数也有广义速度与李代数导数的对应关系:
• 除了使用SO(3)和SE(3)之外,也可以使用SO(3)+平移的方式来表达运动学
• 这种方式称为混合类方法,其实更为常见(可以规避一些SE(3)上的雅可比计算)
机器人学中的状态估计
线速度
角速度

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 46
运动学
• 类似的,也可以在SE(3)上进行数值积分:
• 积分误差可以通过对旋转矩阵部分进行归一化,同时对左下角进行归零化实现
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 47
运动学
• 下面考虑对SO(3), SE(3)的运动学进行线性化
• SO(3)上的标准运动学方程:
• SE(3)上的标准运动学方程:
机器人学中的状态估计
引入扰动:
扰动运动学:
扰动运动学:

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 48
运动学
• 本节略去的内容
• 李代数上的扰动运动学
• 动力学
• 原因:实用当中很少使用SE(3)上的运动学与动力学,通常是SO(3)+t的混合形式
• 扰动运动学更为少见
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 49
第6讲 矩阵李群
• 几何学
• 运动学
• 概率与统计
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 50
概率与统计
• 接下来考虑在SO(3)和SE(3)上的概率与统计问题
• 这事关我们前几章介绍的方法应该如何应用到三维空间
• 对于向量空间,可以谈论: ,但是如何来描述旋转或姿态的不确定性呢?
• 显然李代数是一个向量空间,所以可以在李代数上考虑问题
• 我们可以在李代数上使用加法,或者在李群上使用扰动,这样共三种情况:
机器人学中的状态估计
左中右的关系:
我们默认使用左式

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 51
概率与统计
• 使用左式时,那么随机变量C的形式为:
• 我们说它服从高斯分布,实际指的是:
• 如果旋转发生了改变,例如左乘固定的R: ,那么C’也服从高斯分布:
• 可见,它的性质与正常向量的高斯分布一致
机器人学中的状态估计
或
为了回避周期性问题,通常要假设这个噪声很小
C’的噪声为:

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 52
概率与统计
• 对于SE(3),同理
• SE(3)的左式: ,其中:
• 同样对于T的线性变换T’=RT,其噪声变化为:
• 新的均值和方差为:
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 53
概率与统计
• 案例1:旋转向量的不确定性
• 现在对固定向量x进行旋转,得到y,考虑当旋转不确定时,y的不确定性(y的均值和方差)
• 我们可以
1. 使用蒙特卡洛方法进行模拟
2. 使用sigma point变换
3. 或使用解析方法来求
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 54
概率与统计
• 先来看解析方法,对exp进行泰勒展开:
• 对y取均值时,因为噪声为高斯分布,奇数项期望为零,偶数部分计算二阶和四阶的
机器人学中的状态估计
 高阶的需要用到isserlis定理,前面课程略
掉了,所以这边也只给结论,不作解释
 所以,E[y]并不等于Cx的均值,实际上会
有一些偏移

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 55
概率与统计
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 56
• 案例2:姿态的组合
• 考虑两个带有不确定性的姿态进行组合: ,组合后成为:
• 按照噪声的定义,把扰动写出来:
• 利用Ad把噪声项移到一侧:
• 令 ,那么利用BCH展开噪声项:
• 假设两个噪声项独立,那么这里列出的项里,只有第4阶是有值的
• 故,保留到3阶项时,可以认为组合之后的均值与均值之组合是一样的
• 协方差推导比较复杂,只给结论:
概率与统计
机器人学中的状态估计
其中

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 57
概率与统计
• Pose组合的实验
• 设两个随机Pose变量为:
• 分别用蒙特卡洛、二阶、四阶和sigma
point考察其组合之后的分布情况
机器人学中的状态估计
协方差误差表明,二阶方法与sigma point方法类似,四阶方法
明显优于其他

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 58
概率与统计
• 其余几个案例,请同学们自己阅读(多个Pose组合案例、相机观测路标案例)
• 小结
• 本节课介绍了:
• 如何通过SO(3), SE(3)表达旋转和姿态;
• so(3)、se(3)与李群的关系
• 利用so(3)和se(3)进行求导、求差、求不确定性的方式
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 59
习题
• 课后习题1-5, 7, 8, 11, 12
机器人学中的状态估计

<!-- course-full-migration:phyai:09-机器人学中的状态估计-fbf1b389 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 09-机器人学中的状态估计 · 第7讲位姿估计问题-2020.6.4

State Estimation for Robotics: a Matrix Lie Group Approach
机器人学中的状态估计
Timothy Barfoot 著 高翔,谢晓佳等 译
Slides by Xiang Gao
2020年春
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/5 2
• 点云对准
• 点云跟踪
• 位姿图松驰化
第7讲 位姿估计问题
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/5 3
• 前面我们介绍了
• 通常向量空间的状态估计理论
• 三维空间的矩阵李群
• 本节课与下节课
• 该领域内的一些典型问题比如点云配准/SLAM等
• 本章重点将放在前两个问题上,尤其是第二个问题
• 由于书本没有课后习题,我们将这里的一些推导作为习题
机器人学中的状态估计
内容回顾

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/5 4
• 点云对准
• 点云跟踪
• 位姿图松驰化
机器人学中的状态估计
第7讲 位姿估计问题

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/5 5
• 点云对准:通过最小二乘来解决两个三维点云之间的对准问题
• 常见的场景:激光Odom,点云拼接等
机器人学中的状态估计
常见的解法是ICP
不过旋转部分可以用各种不同方式来表达
• 四元数
• 旋转矩阵
• 变换矩阵
点云对准

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/5 6
• 点云对准问题
• 背景:
机器人学中的状态估计
惯性系:
机器人系: 并随时间运动
存在M个点: ,j=1, ..., M
这些点在i系下坐标已知:
机器人对M个三维点观测:
希望推断机器人本体的旋转和平移
点云对准

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/5 7
• 单位四元数解法
• 定义齐次坐标
• 那么它们满足:
• 写成四元数坐标变换形式:
机器人学中的状态估计
 此问题中,四元数q和平移r可看成v系到i系的变换
 +算符把四元数乘法变成矩阵乘法
点云对准

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/5 8
• 误差项: 处理一下:
• 那么目标函数为:
• 写开:
机器人学中的状态估计
 由于q为单位四元数,这个处理不影响目标函数
 w为权重
拉格朗日乘子
使得q为单位四元数
点云对准

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/5 9
• 求上式对各变量导数并令其为零:
• 第二式为零得到:
机器人学中的状态估计
其中:
 这个并不是非常直观,留作习题
 提示:使用书本(6.19)-(6.21)帮助证明
 物理意义:y为观测质心,p为世界质心
点云对准

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/5 10
• r代入第1式并使之为零,得:
• 其中:
• 可见这是一个特征值问题,q是特征向量,lambda为特征值
• 如果W特征值为正且无重根,取q为最小特征值对应的单位特征向量,使得q长度为1
• W是半正定的,它的特征值至少非负
机器人学中的状态估计
 这步可以用上一步结果
点云对准

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/5 11
• 代入原目标函数:
• 因此,选择最小特征值时使得原问题最小化
• 当W奇异时,问题退化,将在后面讨论
• 解得q后,转为矩阵表达即得旋转矩阵:
机器人学中的状态估计
点云对准

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/5 12
• 旋转矩阵解法
• 类似前文,定义点云的观测和世界坐标:
• 同时把质心、权重和也定义出来:
• 这和上文大同小异,但符号使用3x1的非齐次坐标。
机器人学中的状态估计
点云对准

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/5 13
• 每个点的误差:
• 整体误差:
• 首先分离平移量:
• 写成r的表达式并代入目标函数:
• 这允许我们:(1)找C使得第一项最小化;(2)计算d使得第二项为零;
机器人学中的状态估计
s.t. C为旋转矩阵
 代入后有一个交叉项,但求和后为零
点云对准

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/5 14
• 对C的部分,有:
• 中间项求和后:
机器人学中的状态估计
其中:
点云对准

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/5 15
• 那么,定义仅关于C的代价函数,既能最小化原问题,又保证C满足旋转矩阵约束:
• 求目标函数关于各变量导数:
• 第一项为零给出:
机器人学中的状态估计
 用到的矩阵求导公式:
点云对准
其中

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/5 16
• 也可以不使用拉格朗日乘子,得到李群的方法
• 设旋转矩阵左扰动:
• 利用左扰动的定义式:
机器人学中的状态估计
设导数为零,得到:
此式说明L为对称矩阵
取转置右乘C后得到:
点云对准

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/5 17
• 之后的推导有简略版和完整版两个版本,我们课上推导简略版,完整版留给同学自己阅读
• 假设: 根据: ,那么它自乘自己转置时,得:
• 相当于对WW^T做Cholesky分解,于是:
• 于是:
• 这和我们之前提到把R转到SO(3)上的投影是一致的:
机器人学中的状态估计
 矩阵平方根:将矩阵对角化,然
后对特征值矩阵求平方根即可
 实对称矩阵有效
点云对准

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/5 18
• 完整版(思路)
• 不假设det(W)>0的条件(det(W)>0意味着点云的形状正常且不退化)
• 讨论W的奇异值情况
• 完整版的详细推导留给同学课后完成
机器人学中的状态估计
点云对准

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/5 19
• 完整版结论
• 如果W满足下列三种条件之一:
1. det(W) >0
2. det(W)<0, W的最小奇异值不重复
3. rank(W)=2
• 那么解法为:
1. W作奇异值分解:
2. 设
3. 那么:
• 平移部分由质心给出
机器人学中的状态估计
 如果C存在唯一全局解,那么它的解必为此式
 如果不存在唯一全局解,那么C存在无数种解
点云对准

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/5 20
• 变换矩阵解法
• 使用之前定义好的变量:
• 注意使用SE(3)时,要用齐次坐标
• 误差定义为:
• 目标函数:
机器人学中的状态估计
点云对准

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/5 21
• 使用SE(3)上的左扰动,在工作点附近添加左扰动为:
• 那么目标函数变为:
• 其中 ,并且
• 整个问题是一个无约束优化问题(且是二次的)
机器人学中的状态估计
点云对准

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/5 22
• 直接用目标函数对扰动求导:
• 令其为零,得到最优的扰动量:
• 该式给出了迭代步长的解法,但公式里z是依赖于T的工作点的
• 下面进行化简
机器人学中的状态估计
点云对准

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/5 23
• 左侧:
• 其中:
• 花体M形如广义质量矩阵,为常量
机器人学中的状态估计
点云对准

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/5 24
• 右侧:
• 其中:
• 那么每一次迭代可由: 给出
• 该解法只和当时工作点取值相关,因此可以不断迭代至收敛
机器人学中的状态估计
点云对准

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/5 25
• 小结
• 关于点云对准问题,我们从四元数、旋转矩阵、SE3流形三种角度来进行了推导
• 它们的结果大同小异,四元数和旋转矩阵可以一步得到,SE3流形则以迭代方式得到
• 常用的推导以旋转矩阵为主,我们需要关心它通常的解与退化条件
机器人学中的状态估计
点云对准

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/5 26
• 点云对准
• 点云跟踪
• 位姿图松驰化
机器人学中的状态估计
第7讲 位姿估计问题

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/5 27
• 继续考虑上面提到的问题,但这时认为机器
人在随时间运动
• 以SE(3)变量表达机器人变换矩阵:
• 初始值: 以及它的不确定性
• 下面我们给出运动方程与观测方程,并给出
对应的EKF滤波算法与优化算法
机器人学中的状态估计
 注意这时候T的平移部分不再是坐标
点云跟踪

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/5 28
• 运动方程(连续) 使用SE(3)的运动学
• 广义速度也受噪声影响:
• 于是把这个运动分成两个部分:
机器人学中的状态估计
线速度
角速度
离散化后:
真正的噪声:
点云跟踪

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/5 29
• 测量模型:
• 其中:
• 测量噪声:
• 该方程相对于T的线性化:
机器人学中的状态估计
为齐次坐标 为齐次转非齐次的矩阵
点云跟踪

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/5 30
• 推导过程中的符号:
机器人学中的状态估计
下面先看EKF,然后看MAP估计
点云跟踪

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/5 31
• EKF预测: 均值 方差
• 线性化处系数矩阵为:
• 于是预测的协方差变为:
机器人学中的状态估计
点云跟踪

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/5 32
• 校正部分
• 测量模型线性化为: 雅可比矩阵:
• 把M个点的观测写到一起:
• 那么校正部分给出:
• 此式用于迭代方差部分
机器人学中的状态估计
点云跟踪

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/5 33
• 校正均值部分
• 先计算更新量:
• 然后再更新到先验变换矩阵上:
机器人学中的状态估计
综合起来:
这种计算方式保证状态变量一直在SE(3)上
协方差一直定义在李代数空间上
点云跟踪

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/5 34
• MAP解法
• 运动方程误差:
• 测量方程误差:
• 下面考察误差的协方差矩阵(噪声特性)
机器人学中的状态估计
其中:
点云跟踪

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/5 35
• 运动方程:
• 初始值
• 后续:
机器人学中的状态估计
点云跟踪

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/5 36
• 观测模型:
• 于是目标函数为:
• 把M个点合写:
• 目标函数写为:
机器人学中的状态估计
点云跟踪

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/5 37
• 下面对各误差项进给线性化,并给出迭代求解方案
• 工作点设为: ,我们每次求工作点上的一个扰动:
• 每次迭代的工作点统一为:
• 初始误差项:
机器人学中的状态估计
点云跟踪

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/5 38
• 运动误差项:
• 测量误差项:
机器人学中的状态估计
点云跟踪

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/5 39
• 把k时刻所有测量点写在一起,有:
• 于是得到了各个雅可比
机器人学中的状态估计
点云跟踪

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/5 40
• Putting them together
• 在每次高斯-牛顿迭代中,
使用各矩阵:
机器人学中的状态估计
点云跟踪

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/5 41
• 得到高斯-牛顿法的线性方程:
• 其中:
• 把扰动左乘到当前估计值即可:
机器人学中的状态估计
点云跟踪

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/5 42
• 点云对准
• 点云跟踪
• 位姿图松驰化(略)
机器人学中的状态估计
第7讲 位姿估计问题

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/5 43
理论部分:
1. 推导第9页r的表达式;
2. 推导第23页第1个式子;
3. 推导第24页第1个式子;
编程部分
1. 写一段ICP程序,完成两个PCD文件的Pose计算,不允许使用PCL或第三方点云库
机器人学中的状态估计
习题

<!-- course-full-migration:phyai:09-机器人学中的状态估计-75bbd4d8 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 09-机器人学中的状态估计 · 第8讲位姿与点的估计问题

State Estimation for Robotics: a Matrix Lie Group Approach
机器人学中的状态估计
Timothy Barfoot 著 高翔,谢晓佳等 译
Slides by Xiang Gao
2020年春
机器人学中的状态估计

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/12 2
• 光束平差法
• SLAM
机器人学中的状态估计
第8讲 位姿和点的估计问题

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/12 3
• 前面我们介绍了
• 通常向量空间的状态估计理论
• 三维空间的矩阵李群
• 本节课与下节课
• 该领域内的一些典型问题比如点云配准/SLAM等
• 上一节重点介绍了点云配准,尤其是ICP的几种解法
• 本节我们带上Pose,介绍SLAM类方法
机器人学中的状态估计
内容回顾

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/12 4
• 光束平差法
• SLAM
机器人学中的状态估计
第8讲 位姿和点的估计问题

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/12 5
• 光束平差法(Bundle Adjustment)
• 最早用于航拍图像拼接中
• 随着计算机视觉的发展,出现在越来越
多的商业软件里
• “光束”是指点通过相机光心,落在成
像平面上的过程
• “平差”是指误差均分,这个概念在测
绘学中也用到
• 下面从状态估计角度介绍光束平差法
机器人学中的状态估计
光束平差法

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/12 6
• 问题:
• 待估计的状态整体为:
• 即所有时刻的Pose与Point
• 在上节课里,假设Point坐标是已知的
机器人学中的状态估计
光束平差法

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/12 7
• 测量模型
• 我们考虑非线性的测量模型(如相机),而不是像上节课那样,直接测量点的位置
• 定义测量模型:
• 测量中有两处非线性
• 一是把点从世界系变换到当前机器人系
• 二是对机器人系下的3D点进行测量
机器人学中的状态估计
坐标变换 相机投影
光束平差法

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/12 8
• 对非线性测量模型进行基于扰动的线性化
• 因为一阶的实在太简单了,所以这里用了二阶的扰动:
• 我们表达整体的状态量与扰动量:
机器人学中的状态估计
其中:
某一次观测:
光束平差法

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/12 9
• 对于一次观测,扰动后为:
机器人学中的状态估计
 三阶以上舍去
其中:
点圈与空心圈算子:
习题:推导此处一阶与二阶项系数
光束平差法

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/12 10
• 应用相机模型:
机器人学中的状态估计
其中:
(更常见的)一阶近似:
光束平差法

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/12 11
• 线性化之后,可以推导滤波器或者最优化解
• 在有运动方程时,可以类比上一讲,推导EKF与MAP解;
• 无运动方程时,是一个纯BA问题,我们推导最大似然解(无运动先验)
• 误差:
• 目标函数:
机器人学中的状态估计
光束平差法

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/12 12
• 牛顿法:
• 对误差函数进行二阶泰勒展开
• 合并刚才的相机投影与坐标变换,可以把上式写成:
机器人学中的状态估计
其中: 为投影矩阵
光束平差法

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/12 13
• 牛顿法推出的A矩阵(即Hessian)为对称正定矩阵,在高斯牛顿法中会被忽略
• 在重投影误差较小时,这项基本可以忽略;
• 但如果较大(离最优解远),那么可以用它来改善收敛速度
• 然而,虽然收敛快,但每步的计算变多了
• MLE线性方程: 解得扰动后,更新当前估计
机器人学中的状态估计
光束平差法

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/12 14
• 高斯-牛顿法:
• 可以不算二阶导数:
机器人学中的状态估计
其中:
光束平差法

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/12 15
• 稀疏性与边缘化
• 在BA中,上述线性方程的解并不是稠密的
• 这是由于每次观测只关联一个点和一个Pose
• 线性方程的求解过程中,把Pose与Point的变量进行分块:
• 那么实际上,由于纯BA中不存在Pose-Pose和Point-Point类型的观测,该矩阵有稀疏结构
机器人学中的状态估计
其中x1为Pose部分,x2为Point部分
光束平差法

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/12 16
• 这种矩阵称为箭头状(Arrow-head)
矩阵,对应的平差法称为Sparse
Bundle Adjustment
• 解SBA可以用Schur方法和Cholesky
方法
机器人学中的状态估计
光束平差法

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/12 17
• Schur法:
• 原问题:
• 得到:
• 于是可以先解第一个,再解第二个
• 第一个中的A22逆并不难算,因为A22是一个对角块矩阵
机器人学中的状态估计
左右同乘:
 注意本书用的Schur法稍有不同
 只有左侧的一半,大部分书和论文
里还有右侧一半
光束平差法

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/12 18
• Cholesky法
• 对A阵进行Cholesky分解:
• 乘法的展开:
机器人学中的状态估计
所以U的各个块都很好算,于是解:
得到c,再解:
得到扰动量即可
光束平差法

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/12 19
• Cholesky法也可以换种方式求解:
• 于是解:
• 即
• 整体上和Schur法大同小异
机器人学中的状态估计
光束平差法

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/12 20
• 光束平差法
• SLAM
机器人学中的状态估计
第8讲 位姿和点的估计问题

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/12 21
• 通常的SLAM除了包含测量方程之外,还会有运动方程
• 增量/批量/滑窗的方式处理SLAM问题都是很常用的
• 这里介绍以李群李代数来处理的方法
• 状态变量:
• 运动:
机器人学中的状态估计
测量:
SLAM

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/12 22
• 运动误差:
• 线性化:
机器人学中的状态估计
SLAM

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/12 23
• 测量误差:
• 线性化:
• 保留一阶,那么:
机器人学中的状态估计
对Pose的 对Point的
SLAM

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/12 24
• 对于整个问题,定义以下整体变量:
机器人学中的状态估计
SLAM

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/12 25
• 那么目标函数的线性方程变为:
• 其中:
• 这也就是类似Bundle Adjustment中的大矩阵方程求解
• 用求解结果更新状态变量:
机器人学中的状态估计
SLAM

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/12 26
• SLAM的稀疏性
• 由于运动方程只引入相邻时刻Pose-Pose类型的约束,因此在分块时:
• 仅使得A11变为三对角块矩阵,A12、A22均不动
• 即使考虑回环检测,也只是使A11变为稠密矩阵,仍然可以使用前面所述的Sparse方法
机器人学中的状态估计
SLAM

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/12 27
• SLAM例子:
• 这种把SLAM问题用图结构来表示的方法称
为图优化方法,一个图对应一个SBA问题
• 图结构与Hessian稀疏结构对应
• 图优化是目前SLAM里用到的主流方法
• 本书介绍的SLAM模型也是SLAM里最为简
单的一种模型
机器人学中的状态估计
SLAM

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/12 28
理论部分:
推导P9页一次项系数与二次项系数
论述题(大作业):
给定一个综合的自动驾驶SLAM问题,含有传感器为:
• RTK
• IMU
• 车速计
• 激光传感器
请建立离散场景下车辆SLAM问题的数学模型,给出批量状态估计的MAP解法,使用矩阵李群方法,
推导其线性化后模型(可以认为各传感器已符合某个给定的时间同步方案)。
该问题有一定的自由发挥空间,大家可以自己定义系统级别的处理方式。例如,IMU部分可以先与
车速组合,得到相对运动估计,再作为系统相对运动的一次观测;或者也可以将IMU原始数据模型考虑
进来,估计自身参数。
机器人学中的状态估计
习题

State Estimation for Robotics: a Matrix Lie Group Approach
机器人学中的状态估计
最后想和大家分享的话

State Estimation for Robotics: a Matrix Lie Group Approach
2020/6/12 30
• 本门课程已至尾声,通过本课程的学习,我们完成了:
• 对书上重点内容的深入介绍与亲自推导
• 熟悉了LG/NLNG系统下的状态估计原理
• 熟悉了三维空间李群李代数的处理方式
• 能够自己完成一些公式的推导,对实际问题,能够找到合适的理论进行分析、解决
• 虽然这个课程
• 全是公式
• 没有好看的图片(不像CV类或点云类课程)
• 非常难懂
• 但实际上我们也完整地学习下来了
• 再回过头看前面几章,是什么感觉?
机器人学中的状态估计
世上无难事,只要肯登攀。
仿佛就像一场悬疑电影。初看时杂乱无章,
每个人物都是凭空出现,每个情节都没有
来由,然而当答案揭晓,蓦然回看,它们
正以最合适的顺序放在那里,不偏不倚。
最后想和大家分享的话

State Estimation for Robotics: a Matrix Lie Group Approach
机器人学中的状态估计
谢谢!
Thanks for your attention!

## 推荐学习资源

- [Probabilistic Robotics（Thrun 等）](https://www.probabilistic-robotics.org/)
- [IMU 预积分论文 (arXiv:1512.00893)](https://arxiv.org/abs/1512.00893)
- [GTSAM 官方文档](https://gtsam.org/)
- [Ceres Solver 文档](http://ceres-solver.org/)
- [Modern Robotics 控制章节](https://modernrobotics.northwestern.edu/)

## 关联技能点

→ `slam`、`ro-control`、`coord`、`proprio-fusion`、`radar`、`ad-percep-lib`

