+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "线性代数"
skill_id = "math-linear"
level = "入门"
status = "mastered"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "向量空间、SVD/特征分解、正定矩阵、范数、矩阵分解"
math = false
source = "sources/content/skills/math-linear.md"
+++

# 线性代数

> **等级**：入门 ｜ **子领域**：数学基础 ｜ **技能 ID**：`math-linear`

## 技能概述

向量空间、SVD/特征分解、正定矩阵、范数、矩阵分解

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AI Basics/DeepLearning-master | 2 线性代数.pdf | PDF |

## 学习路径

结合上表本地课程与论文实战，按「入门」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AI Basics/动手学机器学习/机器学习-吴恩达/Coursera-ML-AndrewNg-Notes-master/docx/机器学习个人笔记完整版v5.52.docx`（sha `e1267d038475`）· 机器学习个人笔记完整版v5.52

目录
第1周	1
1、	引言(Introduction)	1
1.1 欢迎	1
1.2 机器学习是什么？	4
1.3 监督学习	6
1.4 无监督学习	10
2、	单变量线性回归(Linear Regression with One Variable)	15
2.1 模型表示	15
2.2 代价函数	17
2.3 代价函数的直观理解I	19
2.4 代价函数的直观理解II	20
2.5 梯度下降	21
2.6 梯度下降的直观理解	24
2.7 梯度下降的线性回归	27
2.8 接下来的内容	29
3、	线性代数回顾(Linear Algebra Review)	30
3.1 矩阵和向量	30
3.2 加法和标量乘法	31
3.3 矩阵向量乘法	32
3.4 矩阵乘法	33
3.5 矩阵乘法的性质	34
3.6 逆、转置	35
第2周	36
4、	多变量线性回归(Linear Regression with Multiple Variables)	36
4.1 多维特征	36
4.2 多变量梯度下降	38
4.3 梯度下降法实践1-特征缩放	40
4.4 梯度下降法实践2-学习率	41
4.5 特征和多项式回归	42
4.6 正规方程	43
4.7 正规方程及不可逆性（选修）	45
5、	Octave教程(Octave Tutorial)	48
5.1 基本操作	48
5.2 移动数据	55
5.3 计算数据	63
5.4 绘图数据	71
5.5 控制语句：for，while，if语句	77
5.6 向量化	83
5.7 工作和提交的编程练习	87
第3周	89
6、	逻辑回归(Logistic Regression)	89
6.1 分类问题	89
6.2 假说表示	91
6.3 判定边界	93
6.4 代价函数	95
6.5 简化的成本函数和梯度下降	99
6.6 高级优化	102
6.7 多类别分类：一对多	106
7、	正则化(Regularization)	109
7.1 过拟合的问题	109
7.2 代价函数	111
7.3 正则化线性回归	113
7.4 正则化的逻辑回归模型	114
第4周	116
8、	神经网络：表述(Neural Networks: Representation)	116
8.1 非线性假设	116
8.2 神经元和大脑	118
8.3 模型表示1	122
8.4 模型表示2	125
8.5 特征和直观理解1	127
8.6 样本和直观理解II	129
8.7 多类分类	131
第5周	132
9、	神经网络的学习(Neural Networks: Learning)	132
9.1 代价函数	132
9.2 反向传播算法	134
9.3 反向传播算法的直观理解	137
9.4 实现注意：展开参数	139
9.5 梯度检验	140
9.6 随机初始化	142
9.7 综合起来	143
9.8 自主驾驶	144
第6周	147
10、	应用机器学习的建议(Advice for Applying Machine Learning)	147
10.1 决定下一步做什么	147
10.2 评估一个假设	150
10.3 模型选择和交叉验证集	152
10.4 诊断偏差和方差	154
10.5 正则化和偏差/方差	156
10.6 学习曲线	158
10.7 决定下一步做什么	160
11、	机器学习系统的设计(Machine Learning System Design)	162
11.1 首先要做什么	162
11.2 

### 来源：`AI Basics/动手学机器学习/机器学习-吴恩达/Coursera-ML-AndrewNg-Notes-master/markdown/SUMMARY.md`（sha `345e4eadf0fc`）· SUMMARY

# 斯坦福大学2014机器学习教程中文笔记目录

* [第一周](week1.md)

一、 引言(**Introduction**)

1.1 欢迎

1.2 机器学习是什么？

1.3 监督学习

1.4 无监督学习

二、单变量线性回归**(Linear Regression with One Variable**)

2.1 模型表示

2.2 代价函数

2.3 代价函数的直观理解I

2.4 代价函数的直观理解II

2.5 梯度下降

2.6 梯度下降的直观理解

2.7 梯度下降的线性回归

2.8 接下来的内容

三、线性代数回顾(**Linear Algebra Review**)

3.1 矩阵和向量

3.2 加法和标量乘法

3.3 矩阵向量乘法

3.4 矩阵乘法

3.5 矩阵乘法的性质

3.6 逆、转置

* [第二周](week2.md)

四、多变量线性回归(**Linear Regression with Multiple Variables**)

4.1 多维特征

4.2 多变量梯度下降

4.3 梯度下降法实践1-特征缩放

4.4 梯度下降法实践2-学习率

4.5 特征和多项式回归

4.6 正规方程

4.7 正规方程及不可逆性（选修）

五、Octave教程(**Octave Tutorial**)

5.1 基本操作

5.2 移动数据

5.3 计算数据

5.4 绘图数据

5.5 控制语句：**for**，**while**，**if**语句

5.6 向量化 88

5.7 工作和提交的编程练习

* [第三周](week3.md)

六、逻辑回归(**Logistic Regression**)

6.1 分类问题

6.2 假说表示

6.3 判定边界

6.4 代价函数

6.5 简化的成本函数和梯度下降

6.6 高级优化

6.7 多类别分类：一对多

七、正则化(**Regularization**)

7.1 过拟合的问题

7.2 代价函数

7.3 正则化线性回归

7.4 正则化的逻辑回归模型

* [第四周](week4.md)

第八、神经网络：表述(**Neural Networks: Representation**)

8.1 非线性假设

8.2 神经元和大脑

8.3 模型表示1

8.4 模型表示2

8.5 样本和直观理解1

8.6 样本和直观理解II

8.7 多类分类

* [第五周](week5.md)

九、神经网络的学习(**Neural Networks: Learning**)

9.1 代价函数

9.2 反向传播算法

9.3 反向传播算法的直观理解

9.4 实现注意：展开参数

9.5 梯度检验

9.6 随机初始化

9.7 综合起来

9.8 自主驾驶

* [第六周](week6.md)

十、应用机器学习的建议(**Advice for Applying Machine Learning**)

10.1 决定下一步做什么

10.2 评估一个假设

10.3 模型选择和交叉验证集

10.4 诊断偏差和方差

10.5 正则化和偏差/方差

10.6 学习曲线

10.7 决定下一步做什么

十一、机器学习系统的设计(**Machine Learning System Design**)

11.1 首先要做什么

11.2 误差分析

11.3 类偏斜的误差度量

11.4 查准率和查全率之间的权衡

11.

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

### 来源：`AI Basics/DeepLearning-master/2 线性代数.pdf`（sha `daa36bca51fa`）· 第6页

深度学习：线性代数 朱明超
接下来求解最优的变换 D 。由于我们需要将 D 应⽤到所有的 xi 上，所以我们需要最优化：
D⋆ = arg min
D
√∑
i,j
(x(i) j − r(x(i))j )2
s.t. D⊤D = Il
(26)
为了⽅便，我们考虑 l = 1 的情况，此时问题简化为：
d⋆ = arg min
d
∑
i
(x(i) j − dd⊤x (i) ))2
s.t. d⊤d = 1
(27)
考虑 F 范数，并进⼀步的推导：
d⋆ = arg max
d
Tr(d⊤X ⊤Xd)
s.t. d⊤d = 1
(28)
优化问题可以⽤特征分解来求解。但实际计算时，我们会采⽤如下⽅式计算：
PCA 将输⼊ x 投影表⽰成 c。c 是⽐原始输⼊维数更低的表⽰，同时使得元素之间线性⽆关。假设有⼀个 m × n 的矩阵 X，数据的均值为零，即
E[x] = 0，X 对应的⽆偏样本协⽅差矩阵：Var [x] = 1 m−1 X ⊤X。
PCA 是通过线性变换找到一个 Var [c] 是对角矩阵的表⽰ c = V ⊤x ，矩阵 X 的主成分可以通过奇异值分解 (SVD) 得到，也就是说主成分是 X
的右奇异向量。假设 V 是 X = U ΣV ⊤ 奇异值分解的右奇异向量，我们得到原来的特征向量⽅程：
X ⊤X = (U ΣV ⊤)⊤U ΣV ⊤ = V Σ⊤U ⊤U ΣV ⊤ = V Σ2V ⊤ (29)
因为根据奇异值的定义 U ⊤U = I 。因此 X 的⽅差可以表⽰为：Var [x] = 1 m−1 X ⊤X = 1 m−1 V Σ2V ⊤。
所以 c 的协⽅差满⾜：Var [c] = 1 m−1 C⊤C = 1 m−1 V ⊤X ⊤XV = 1 m−1 V ⊤V Σ2V ⊤V = 1 m−1 Σ2，因为根据奇异值定义 V ⊤V = I 。c 的协⽅差是对
⾓的，c 中的元素是彼此⽆关的。
以 iris 数据为例，展⽰ PCA 的使⽤。
[12]: import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
%matplotlib inline
[13]: # 载入数据
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['label'] = iris.target
df.columns = ['sepal length', 'sepal width', 'petal length', 'petal width', 'label']
df.label.value_counts()
[13]: 2 50
1 50
0 50
Name: label, dtype: int64
[14]: # 查看数据
df.tail()
[14]: sepal length sepal width petal length petal width label
145 6.7 3.0 5.2 2.3 2
146 6.3 2.5 5.0 1.9 2
147 6.5 3.0 5.2 2.0 2
148 6.2 3.4 5.4 2.3 2
149 5.9 3.0 5.1 1.8 2
[15]: # 

### 来源：`AI Basics/DeepLearning-master/default.pdf`（sha `8491525a7a84`）· 第10页

深度学习：线性代数 朱明超
接下来求解最优的变换 D 。由于我们需要将 D 应⽤到所有的 xi 上，所以我们需要最优化：
D⋆ = arg min
D
√∑
i,j
(x(i) j −r(x(i))j )2
s.t. D⊤D = Il
(1.26)
为了⽅便，我们考虑 l = 1 的情况，此时问题简化为：
d⋆ = arg min
d
∑
i
(x(i) j − dd⊤x (i) ))2
s.t. d⊤d = 1
(1.27)
考虑 F 范数，并进⼀步的推导：
d⋆ = arg max
d
Tr(d⊤X ⊤Xd)
s.t. d⊤d = 1
(1.28)
优化问题可以⽤特征分解来求解。但实际计算时，我们会采⽤如下⽅式计算：
PCA 将输⼊ x 投影表⽰成 c。c 是⽐原始输⼊维数更低的表⽰，同时使得元素之间线性⽆关。假设有⼀个 m×n 的矩阵 X，数据的均值为零，即
E[x] = 0，X 对应的⽆偏样本协⽅差矩阵：Var [x] = 1 m−1 X ⊤X。
PCA 是通过线性变换找到一个 Var [c] 是对角矩阵的表⽰ c = V ⊤x ，矩阵 X 的主成分可以通过奇异值分解 (SVD) 得到，也就是说主成分是 X
的右奇异向量。假设 V 是 X = U ΣV ⊤ 奇异值分解的右奇异向量，我们得到原来的特征向量⽅程：
X ⊤X = (U ΣV ⊤)⊤U ΣV ⊤ = V Σ⊤U ⊤U ΣV ⊤ = V Σ2V ⊤ (1.29)
因为根据奇异值的定义 U ⊤U = I 。因此 X 的⽅差可以表⽰为：Var [x] = 1 m−1 X ⊤X = 1 m−1 V Σ2V ⊤。
所以 c 的协⽅差满⾜：Var [c] = 1 m−1 C⊤C = 1 m−1 V ⊤X ⊤XV = 1 m−1 V ⊤V Σ2V ⊤V = 1 m−1 Σ2，因为根据奇异值定义 V ⊤V = I 。c 的协⽅差是对
⾓的，c 中的元素是彼此⽆关的。
以 iris 数据为例，展⽰ PCA 的使⽤。
[12]: import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
%matplotlib inline
[13]: # 载入数据
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['label'] = iris.target
df.columns = ['sepal length', 'sepal width', 'petal length', 'petal width', 'label']
df.label.value_counts()
[13]: 2 50
1 50
0 50
Name: label, dtype: int64
[14]: # 查看数据
df.tail()
[14]: sepal length sepal width petal length petal width label
145 6.7 3.0 5.2 2.3 2
146 6.3 2.5 5.0 1.9 2
147 6.5 3.0 5.2 2.0 2
148 6.2 3.4 5.4 2.3 2
149 5.9 3.0 5.1 1.8 2
[15

