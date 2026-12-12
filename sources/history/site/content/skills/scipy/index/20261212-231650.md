+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "SciPy"
skill_id = "scipy"
level = "基础"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "数值积分/插值/稀疏矩阵、scipy.optimize 优化器"
math = false
source = "sources/content/skills/scipy.md"
+++

# SciPy

> **等级**：基础 ｜ **子领域**：工具使用 ｜ **技能 ID**：`scipy`

## 技能概述

数值积分/插值/稀疏矩阵、scipy.optimize 优化器

## 知识点拆解

- **数值积分/插值/稀疏矩阵**
- **scipy.optimize 优化器**

## 资料说明

> 本地知识库 `/Users/shengdaolin/Techs/` 暂无与该技能直接对应的文档资料；本节内容基于技能定义整理，关键术语已联网核实。后续如本地补充相关资料，将自动关联到此页。

## 自测

- 能否说清「数值积分/插值/稀疏矩阵」的原理与适用场景？
- 能否说清「scipy.optimize 优化器」的原理与适用场景？

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AutoDrive/00-产品与开发/20250930-面向自动驾驶的C++实战教程-OK/16.面向自动驾驶的C++实战教程（视频 答疑）/面向自动驾驶的C++实战_第5章.pdf`（sha `18893496fc6d`）· 第12页

2. Eigen库
其他语言对线性代数计算的支持
许多编程语言都有优秀的线性代数库，比如：
• Python
• NumPy：事实上的Python科学计算标准库，提供了强大的多维数组对象和相关的线性代数运算。
• SciPy：基于NumPy，提供了更高层的科学计算算法，包括优化、线性代数、积分等。
• 生态位：Python凭借在数据分析、机器学习领域的广泛应用，也拥有了非常完善和流行的线性
代数计算生态。
• MATLAB
• 内置支持：MATLAB本身就是为线性代数和数值计算设计的，内置了丰富的矩阵运算和线性代数
函数。
• LAPACK和BLAS：MATLAB的许多线性代数函数都是基于这两个底层Fortran库实现的。
• 生态位：在科学计算和数值分析研究领域，MATLAB和Fortran传统上拥有最成熟、丰富的线性代
数库。
• R
• base包：R的基础包提供了向量、矩阵数据类型和基本的线性代数运算。
• Matrix包：提供了更全面的稠密和稀疏矩阵运算，以及矩阵分解等高级功能。
而C++作为在工程实现和产品落地方面具有显著优势的语言，也有了自己的主流线性代数计算库
——Eigen。
自动驾驶之心
www.zdjszx.com
2.1 简介

### 来源：`AI Basics/动手学机器学习/机器学习-吴恩达/Coursera-ML-AndrewNg-Notes-master/code/ex3-neural network/ML-Exercise3.ipynb`（sha `4ad72b35763c`）· ML-Exercise3

对于此练习，我们将使用逻辑回归来识别手写数字（0到9）。 我们将扩展我们在练习2中写的逻辑回归的实现，并将其应用于一对一的分类。 让我们开始加载数据集。 它是在MATLAB的本机格式，所以要加载它在Python，我们需要使用一个SciPy工具。

### 来源：`AI Basics/动手学机器学习/机器学习-吴恩达/Coursera-ML-AndrewNg-Notes-master/code/ex8-anomaly detection and recommendation/ML-Exercise8.ipynb`（sha `09e89ff2f95a`）· ML-Exercise8

接下来，我们将实施协同过滤的代价函数。 直觉上，“代价”是指一组电影评级预测偏离真实预测的程度。 代价方程在练习文本中给出。 它基于文本中称为X和Theta的两组参数矩阵。 这些“展开”到“参数”输入中，以便稍后可以使用SciPy的优化包。 请注意，我已经在注释中包含数组/矩阵形状（对于我们在本练习中使用的数据），以帮助说明矩阵交互如何工作。
# cost
<img style="float: left;" src="../img/rcmd_cost.png">

