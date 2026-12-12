+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "MPC"
skill_id = "mpc"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "滚动时域优化、约束处理、OSQP/QP 求解器"
math = false
source = "sources/content/skills/mpc.md"
+++

# MPC

> **等级**：进阶 ｜ **子领域**：数学与控制 ｜ **技能 ID**：`mpc`

## 技能概述

滚动时域优化、约束处理、OSQP/QP 求解器

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AutoDrive/03-规划控制与预测 | L5 MPC.pdf | PDF |
| AutoDrive/03-规划控制与预测 | MPC模型构建.pdf | PDF |
| Learning/03-规划控制与预测 | L5 MPC.pdf | PDF |
| Learning/03-规划控制与预测 | MPC模型构建.pdf | PDF |
| PnC_Codes/PythonRobotics-master | cgmres_nmpc_main.rst | RST |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- Optimal operating points are often near constraints.
- Model Predictive Control Main Concept: Why MPC?
- What to do if something unexpected happens?
- No, only the first one.
- 为了符合MPC的线性模型⽅程表达式， 且满⾜下⾯的微分⽅程，我们分别构建对应的横向模型和纵向模
- 横向模型我们使⽤第四章节中的横向动⼒学模型，具体推导过程⻅第四章课件第52⻚，
- 纵向⽅向使⽤的模型很简单，可以简单的理解为⼀个纵向的PID, 状态⽅程如下
- 这个很好理解，路径的导数等于速度, 并且该等式主要是为了能够帮助整个MPC状态⽅程去凑对应的标
- 准矩阵范式而存在的，而主要需要理解的是下⾯的等式，
- 在这⾥更多的体现出来的是⼀种PID的思想, 我们将其离散化会更好说明这⼀点
- 当 > 0的时候，说明此时的速度误差在正向的变⼤，也就是我们需
- 要控制器施加⼀个负向的控制⼒，使得速度误差降下来，反之 则需要施加⼀个正向的控制⼒，使得我们
- 的速度增加，从而降低我们的速度误差, 从而最终实现我们的⼀个控制效果。
- 种⾮常简陋的纵向建模，但是整体上MPC的状态⽅程原理是这样的, 也能在我们的作业⽰例中获得⼀个
- 我相信看到这⾥很多同学会疑惑为什么前⾯的 没了,因为这⼀项是常数，在我们对
- cost_function求最值的时候，不会影响到我们的结果,所以代价函数如上，且在具体实现mpc代码的时

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。
