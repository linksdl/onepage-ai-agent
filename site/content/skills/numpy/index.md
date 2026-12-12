+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "NumPy"
skill_id = "numpy"
level = "基础"
status = "mastered"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "广播机制、einsum、视图与拷贝、向量化思维"
math = false
source = "sources/content/skills/numpy.md"
+++

# NumPy

> **等级**：基础 ｜ **子领域**：工具使用 ｜ **技能 ID**：`numpy`

## 技能概述

广播机制、einsum、视图与拷贝、向量化思维

## 知识点拆解

- **广播机制**
- **einsum**
- **视图与拷贝**
- **向量化思维**

## 资料说明

> 本地知识库 `/Users/shengdaolin/Techs/` 暂无与该技能直接对应的文档资料；本节内容基于技能定义整理，关键术语已联网核实。后续如本地补充相关资料，将自动关联到此页。

## 自测

- 能否说清「广播机制」的原理与适用场景？
- 能否说清「einsum」的原理与适用场景？
- 能否说清「视图与拷贝」的原理与适用场景？
- 能否说清「向量化思维」的原理与适用场景？

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AI Basics/动手学强化学习/DeepLearning-master/DeepLearning-master/Papers/Deep RL/drl_theories/DeepMind Control Suite.pdf`（sha `e8ffc82aeb7f`）· 第9页

Wrappers can be used to modify the behaviour of control environments:
Pixel observations
By default, Control Suite environments return low-dimensional feature observa-
tions. The pixel.Wrapper adds or replaces these with images.
from d m _ c o n t r o l . suite . wrappers import pixels
env = suite . load ( " cartpole " , " swingup " )
e n v _ a n d _ p i x e l s = pixels . Wrapper ( env )
# Replace existing features by pixel o b s e r v a t i o n s .
e n v _ o n l y _ p i x e l s = pixels . Wrapper ( env , p i x e l _ o n l y = False )
# Pixel o b s e r v a t i o n s in addition to existing features .
Reward visualisation
Models in the Control Suite use a common set of colours and textures for visual
uniformity. As illustrated in the video, this also allows us to modify colours in
proportion to the reward, providing a convenient visual cue.
env = suite . load ( " fish " , " swim " , task_kwargs , v i s u a l i z e _ r e w a r d = True )
5 MuJoCo Python interface
While the environment.Base class is speciﬁc to the Reinforcement Learning sce-
nario, the underlying bindings and mujoco.Physics class provide a general-purpose
wrapper of the MuJoCo engine. We use Python’s ctypes library to bind to MuJoCo
structs, enums and functions.
Functions
The bindings provide easy access to all MuJoCo library functions, automatically
converting NumPy arrays to data pointers where appropriate.
from d m _ c o n t r o l . mujoco . wrapper . m j b i n d i n g s import mjlib
import numpy as np
quat 

### 来源：`AI Basics/动手学强化学习/DeepLearning-master/DeepLearning-master/Papers/Deep RL/drl_theories/DeepMind Control Suite.pdf`（sha `e8ffc82aeb7f`）· 第10页

The Physics class
The Physics class encapsulates MuJoCo’s most commonly used functionality.
Loading an MJCF model
The Physics.from_xml_string() method loads an MJCF model and returns a
Physics instance:
s i m p l e _ M J C F = """
< mujoco >
< worldbody >
< light name =" top " pos ="0 0 1.5"/ >
< geom name =" floor " type =" plane " size ="1 1 .1"/ >
< body name =" box " pos ="0 0 .3" >
< joint name =" up_down " type =" slide " axis ="0 0 1"/ >
< geom name =" box " type =" box " size =".2 .2 .2" rgba ="1 0 0 1"/ >
< geom name =" sphere " pos =".2 .2 .2" size =".1" rgba ="0 1 0 1"/ >
</ body >
</ worldbody >
</ mujoco >
"""
physics = mujoco . Physics . f r o m _ x m l _ s t r i n g ( s i m p l e _ M J C F )
Rendering
The Physics.render() method outputs a numpy array of pixel values.
pixels = physics . render ()
Optional arguments to render can be used to specify the resolution, camera ID
and whether to render RGB or depth images.
Physics.model and Physics.data
MuJoCo’s mjModel and mjData structs, describing static and dynamic simulation
parameters, can be accessed via the model and data properties of Physics. They
contain NumPy arrays that have direct, writeable views onto MuJoCo’s internal
memory. Because the memory is owned by MuJoCo an attempt to overwrite an
entire array will fail:
# This will fail :
physics . data . qpos = np . random . randn ( physics . model . nq )
# This will succeed :
physics . data . qpos [:] = np . random . randn ( physics . model . nq )
Setting the

### 来源：`AI Basics/动手学强化学习/DeepLearning-master/DeepLearning-master/Books/Deep-Learning-with-PyTorch.pdf`（sha `923eba59ed66`）· 第4页

iii
contents
 preface v
1Introducing deep learning and the PyTorch library 1
1.1 What is PyTorch? 2
1.2 What is this book? 2
1.3 Why PyTorch? 3
1.4 PyTorch has the batteries included 10
2It starts with a tensor 15
2.1 Tensor fundamentals 18
2.2 Tensors and storages 22
2.3 Size, storage offset, and strides 24
2.4 Numeric types 30
2.5 Indexing tensors 31
2.6 NumPy interoperability 31
2.7 Serializing tensors 32
2.8 Moving tensors to the GPU 34
2.9 The tensor API 35
3Real-world data representation with tensors 39
3.1 Tabular data 40
3.2 Time series 49
3.3 Text 54
3.4 Images 60
3.5 Volumetric data 63

### 来源：`AI Basics/动手学强化学习/DeepLearning-master/DeepLearning-master/Books/Deep-Learning-with-PyTorch.pdf`（sha `923eba59ed66`）· 第22页

15
It starts with a tensor
Deep learning enables many applications, which invariably consist of taking data in
some form, such as images or text, and producing data in another form, such as
labels, numbers, or more text. Taken from this angle, deep learning consists of
building a system that can transform data from one representation to another. This
transformation is driven by extracting commonalities from a series of examples that
demonstrate the desired mapping. The system might note the general shape of a
dog and the typical colors of a golden retriever, for example. By combining the two
image properties, the system can correctly map images with a given shape and color
to the golden-retriever label instead of a black lab (or a tawny tomcat, for that mat-
ter). The resulting system can consume broad swaths of similar inputs and produce
meaningful output for those inputs.
 The first step of this process is converting the input into floating-point numbers,
as you see in the first step of figure 2.1 (along with many other types of data).
This chapter covers
Tensors, the basic data structure in PyTorch
Indexing and operating on PyTorch tensors to explore
and manipulate data
Interoperating with NumPy multidimensional arrays
Moving computations to the GPU for speed

### 来源：`AI Basics/动手学机器学习/机器学习-吴恩达/Coursera-ML-AndrewNg-Notes-master/markdown/week2.md`（sha `e282b2d967f2`）· 5.6 向量化

参考视频: 5 - 6 - Vectorization (14 min).mkv

在这段视频中，我将介绍有关向量化的内容，无论你是用**Octave**，还是别的语言，比如**MATLAB**或者你正在用**Python**、**NumPy** 或 **Java C C++**，所有这些语言都具有各种线性代数库，这些库文件都是内置的，容易阅读和获取，他们通常写得很好，已经经过高度优化，通常是数值计算方面的博士或者专业人士开发的。

而当你实现机器学习算法时，如果你能好好利用这些线性代数库，或者数值线性代数库，并联合调用它们，而不是自己去做那些函数库可以做的事情。如果是这样的话，那么通常你会发现：首先，这样更有效，也就是说运行速度更快，并且更好地利用你的计算机里可能有的一些并行硬件系统等等；其次，这也意味着你可以用更少的代码来实现你需要的功能。因此，实现的方式更简单，代码出现问题的有可能性也就越小。

举个具体的例子：与其自己写代码做矩阵乘法。如果你只在**Octave**中输入$a$乘以$b$就是一个非常有效的两个矩阵相乘的程序。有很多例子可以说明，如果你用合适的向量化方法来实现，你就会有一个简单得多，也有效得多的代码。

让我们来看一些例子：这是一个常见的线性回归假设函数：${{h}_{\theta }}(x)=\sum\limits_{j=0}^{n}{{{\theta }_{j}}{{x}_{j}}}$

如果你想要计算$h_\theta(x)$ ，注意到右边是求和，那么你可以自己计算$j = 0$ 到$ j = n$ 的和。但换另一种方式来想想，把 $h_\theta(x)$ 看作$\theta^Tx$，那么你就可以写成两个向量的内积，其中$\theta$就是$\theta_0$、$\theta_1$、$\theta_2$，如果你有两个特征量，如果 $n = 2$，并且如果你把 $x$ 看作$x_0$、$x_1$、$x_2$，这两种思考角度，会给你两种不同的实现方式。

![](/onepage-ai-agent/techs/c3f17a35d0fa.png)

比如说，这是未向量化的代码实现方式：

![](/onepage-ai-agent/techs/ea82fb6587bc.png)

计算$h_\theta(x)$是未向量化的，我们可能首先要初始化变量 $prediction$ 的值为0.0，而这个变量$prediction$ 的最终结果就是$h_\theta(x)$，然后我要用一个 **for** 循环，$j$ 取值 0 到$n+1$，变量$prediction$ 每次就通过自身加上$ theta(j) $乘以 $x(j)$更新值，这个就是算法的代码实现。

顺便我要提醒一下，这里的向量我用的下标是0，所以我有$\theta_0$、$\theta_1$、$\theta_2$，但因为**MATLAB**的下标从1开始，在 **MATLAB** 中$\theta_0$，我们可能会用 $theta(1)$ 来表示，这第二个元素最后就会变成，$theta(2$) 而第三个元素，最终可能就用$theta(3)$表示，因为**MATLAB**中的下标从1开始，这就是为什么这里我的 **for 循环**，$j$取值从 1 直到$n+1$，而不是从 0 到 $n$。这是一个未向量化的代码实现方式，我们用一个 **for 循环**对 $n$ 个元素进行加和。

作为比较，接下来是向量化的代码实现：

![](../im

