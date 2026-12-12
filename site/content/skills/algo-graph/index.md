+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "图论"
skill_id = "algo-graph"
level = "入门"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "邻接矩阵/表、BFS/DFS、拓扑排序（Kahn）、最短路（Dijkstra/Bellman-Ford/Floyd）、MST（Kruskal/Prim）"
math = false
source = "sources/content/skills/algo-graph.md"
+++

# 图论

> **等级**：入门 ｜ **子领域**：算法与数据结构 ｜ **技能 ID**：`algo-graph`

## 技能概述

邻接矩阵/表、BFS/DFS、拓扑排序（Kahn）、最短路（Dijkstra/Bellman-Ford/Floyd）、MST（Kruskal/Prim）

## 知识点拆解

- **邻接矩阵/表**
- **BFS/DFS**
- **拓扑排序（Kahn）**
- **最短路（Dijkstra/Bellman-Ford/Floyd）**
- **MST（Kruskal/Prim）**

## 资料说明

> 本地知识库 `/Users/shengdaolin/Techs/` 暂无与该技能直接对应的文档资料；本节内容基于技能定义整理，关键术语已联网核实。后续如本地补充相关资料，将自动关联到此页。

## 自测

- 能否说清「邻接矩阵/表」的原理与适用场景？
- 能否说清「BFS/DFS」的原理与适用场景？
- 能否说清「拓扑排序（Kahn）」的原理与适用场景？
- 能否说清「最短路（Dijkstra/Bellman-Ford/Floyd）」的原理与适用场景？
- 能否说清「MST（Kruskal/Prim）」的原理与适用场景？

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AI Basics/动手学计算机视觉/Hands-on-CV/第9章 图像分割/.ipynb_checkpoints/图像分割-checkpoint.ipynb`（sha `f65eeb67c8fc`）· 图像分割-checkpoint

基于图论的方法利用图论领域的理论和方法，将图像映射为带权无向图，因此我们便将图像分割问题转化为图的顶点划分问题，之后便可以利用最小剪切准则得到图像的最佳分割。此类方法把图像分割问题与图的最小割（MIN-CUT）问题相关联，通常做法是将待分割的图像映射为带权无向图$\mathbf{G}=(\mathbf{V}，\mathbf{E})$，其中，$\mathbf{V}={v_1, v_2,...,v_n}$是顶点的集合，$\mathbf{E}$为边的集合。图中的每个节点$n \in \mathbf{V}$对应于图像中的每个像素，每条边$e \in \mathbf{E}$连接着一对相邻的像素，边的权值$w(v_i,v_j)$表示相邻像素之间在灰度、颜色或纹理方面的非负相似度，其中，$(v_i,v_j)\in \mathbf{E}$。而对图像的分割就是对图的剪切，被分割的每个区域对应着图中的一个子图，如图 9-2 所示。

<center>
    <img style="border-radius: 0.3125em;"
    src="2.png" width=400>
    <br>
    <div style="color:orange;
    display: inline-block;
    color: #999;
    padding: 2px;">图9-2 图像分割与图的剪切</div>
</center>

分割的原则就是使划分后的子图在内部保持相似度最大，而子图之间的相似度保持最小。我们以一个两类的分割为例，把$\mathbf{G}=(\mathbf{V}，\mathbf{E})$分成两个子集$\mathbf{A},\mathbf{B}$；令$\mathbf{A} \cup \mathbf{B} = \mathbf{V}$，$cut(\mathbf{A},\mathbf{B}) = \sum_{\mu \in \mathbf{A},v \in \mathbf{B}}w(\mu, v)$ , 其中$w(\mu, v)$是权重, 最小割就是让$cut(\mathbf{A},\mathbf{B})$值最小的分割。Ncut（Normalized Cut）算法是一个代表性的基于图的图像分割算法。

<center>
    <img style="border-radius: 0.3125em;"
    src="3.png" width=400>
    <br>
    <div style="color:orange;
    display: inline-block;
    color: #999;
    padding: 2px;">图9-3 MIN-CUT分割图中节点</div>
</center>

要想理解Ncut与MIN-CUT之间的关系，我们先看图 9-3。我们假设当满足最小割时，红色的边就是分割的边界，但当我们实际运用最小割的时候，结果往往如图 9-4 所示。

<center>
    <img style="border-radius: 0.3125em;"
    src="4.png" width=400>
    <br>
    <div style="color:orange;
    display: inline-block;
    color: #999;
    padding: 2px;">图9-4 MIN-CUT可能存在的问题</div>
</center>

这种情况很容易

### 来源：`AutoDrive/02-传感器标定与融合/20230810-多传感器融合跟踪全栈教程/多传感器融合跟踪全栈教程.pdf`（sha `af8c38f5d81d`）· 第2页

多传感器的使⽤为感知系统提供了丰富的原始环境信息，但如何将不同传感器获取的信息有效融合起来，并
形成对于⾃⻋周围环境和交通参与者状态的最终估计，同样是⼀个关键问题。⽽且，感知系统不是仅对某⼀
刻的环境进⾏感知，⽽是要对随时间变化的环境状态进⾏持续地感知和跟踪。
这⼀过程中最⼤的问题是不确定性，环境状态本身的变化存在不确定性，传感器的测量和检测结果也存在不
确定性。归根到底，感知系统是要从充满不确定性的数据中，估计尽可能确定的结果。⽽处理泛机器⼈领域
中感知的不确定性并不是⼀个新问题，以⻉叶斯理论为核⼼的概率体系为研究者提供了最优的数学⼯具。
学习难度⼤
基于⻉叶斯滤波的融合跟踪技术，已经成为⼯业界实现多传感器融合感知的主流⽅案。这⼀技术既有严谨优
美的数学理论，⼜便于⼯程化落地，可以在不同的传感器配置⽅案上快速迁移，并且能充分发挥不同传感器
的各⾃特点。
⽽这⼀⽅案在数学性和⼯程化上的优点却⼜为初学者带来了很多困难，⼀⽅⾯，它要求掌握⼀定的概率论基
础和对⻉叶斯滤波的深度理解，另⼀⽅⾯，它涉及到状态估计、平⾯⼏何、图论、轨迹管理等多⽅⾯算法的
⼯程化实现，导致许多⼈接触这个领域很久也只是知其然⽽不知其所以然。
⾃动驾驶之⼼在认真调研后，推出了我们的多传感器融合跟踪的课程，满满的⼲货，真正做到帮助0基础的同
学⾼效学习，快速掌握每⼀个知识点！

