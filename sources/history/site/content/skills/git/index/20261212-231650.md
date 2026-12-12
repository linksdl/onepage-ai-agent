+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Git"
skill_id = "git"
level = "基础"
status = "mastered"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "分支模型、rebase/merge、PR 流程与代码评审、submodule"
math = false
source = "sources/content/skills/git.md"
+++

# Git

> **等级**：基础 ｜ **子领域**：工具使用 ｜ **技能 ID**：`git`

## 技能概述

分支模型、rebase/merge、PR 流程与代码评审、submodule

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| Learning/LLMs-Git | process_dataset.ipynb | IPYNB |
| Learning/LLMs-Git | pretrain.ipynb | IPYNB |
| AutoDrive/03-规划控制与预测 | L2 Vehicle Longitudinal Control.pdf | PDF |
| Learning/03-规划控制与预测 | L2 Vehicle Longitudinal Control.pdf | PDF |
| PnC_Codes/PythonRobotics-master | pull_request_template.md | MD |
| PnC_Codes/PythonRobotics-master | bug_report.md | MD |
| LLMs/llm-cookbook | 2. 模型、提示和解析器 Models, Prompts and Output Parsers.md | MD |
| LLMs/llm-cookbook | 6. 处理输入-链式 Prompt Chaining Prompts.md | MD |

## 学习路径

结合上表本地课程与论文实战，按「基础」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AI Basics/DeepLearning-master/11 实践方法论.pdf`（sha `d8dca8167ee7`）· 第1页

实践⽅法论
朱明超
Email: deityrayleigh@gmail.com
Github: github.com/MingchaoZhu/DeepLearning
1 实践方法论
到⽬前为⽌，我们⼀直在谈论很多内容，涉及深度学习的理论⽅⾯。但是，理论与实际可⾏之间还存在很⼤差距。⼈们可能需要做出各种选择，包
括收集哪种类型的数据，在哪⾥找到该数据，是否应该收集更多数据，更改模型复杂性，更改 (添加/删除) 正则化，改进优化，调试软件实现等等。
建议的实⽤设计过程如下：
1. 确定⽬标，决定使⽤什么样的度量指标 (即⽤⼀个单⼀的数字指标来评估你的模型)——这代表了最终⽬标。这个度量指标的选择取决于该系
统旨在解决的问题。
2. 尽快建⽴端到端的工作流程，包括评估所需指标。也就是说，我们在设计⼀个系统时，要考虑 “数据”、“模型” 和 “分析” 三个模块的实现。要
尽快保证系统可以正确接受输⼊并预处理 (“数据” 模块)，系统可以以正确的格式⽣成输出 (“模型” 模块)，系统可以计算度量指标并可视化结
果 (“分析” 模块)。于是，我们最早在设计 “模型” 模块时，可以先⽤⼀个⾮常简单的模型。接下来，我们就可以只专注于改进 “模型” 模块中
的模型，然后就可以⽴即获得最终结果，并检查该改进是否优化了度量指标。
3. 很好地对系统进⾏检测，以确定性能瓶颈，这需要诊断哪些部分的性能比预期的差，并了解导致性能不佳的原因——过拟合、⽋拟合、建模问
题、数据问题、软件实现错误等等。
4. 根据上述诊断，可以通过添加更多数据、增加模型的容量、调整超参数或通过更好的标注来改善数据质量等等来不断地改进算法。
为此，本章讨论的内容包括如下：
• 性能度量指标
• 默认的基准模型
• 确定是否收集更多数据
• 选择超参数
• 调试策略
2 性能度量指标
如上所述，决定使⽤哪种错误指标⾮常重要，因为这最终将指导你如何取得进展。它应该⾜以代表你要实现的最终⽬标。例如，我们考虑⼀个
⼆分类问题–良/恶性乳腺癌肿瘤预测。现在，选择什么合理的指标来代表这⾥的最终⽬标呢？
2.1 错误率与准确性
⾸先考虑错误率 (Error rate) 和准确性 (Accuracy)。
• 错误率：分类错误的样本数占样本总数的⽐例 err。
• 准确性：分类正确的样本数占样本总数的⽐例 acc = 1 − err。
现在，我们考虑⼀种情况，如果我们有 1000 个样本，其中 995 个是良性的，只有 5 个⼈是恶性的。假设我们只关注预测的错误率与准确性，那么
如何设计好的模型？可以设计模型⽆论是什么样本输⼊，全部输出良性。此时的准确性是 99.5%，是不是很满意呢？但这种模型根本没有⽤。所以
说对于数据的类别存在不平衡的情况，不能只看错误率/准确性。
这便引出了查准率、查全率、ROC、AUC。
2.2 查准率、查全率与 F1 值
2.2.1 混淆矩阵
⾸先定义混淆矩阵 (Confusion matrix)：
Positive Prediction Negative Prediction
Positive Class TP FN
Negative Class FP TN
1

### 来源：`AI Basics/DeepLearning-master/2 线性代数.pdf`（sha `daa36bca51fa`）· 第1页

线性代数
朱明超
Email: deityrayleigh@gmail.com
Github: github.com/MingchaoZhu/DeepLearning
1 标量, 向量, 矩阵, 张量
1. 标量 (Scalar): 表⽰⼀个单独的数，通常⽤斜体⼩写字母表⽰，如 s ∈ R, n ∈ N。
2. 向量 (Vector)：表⽰一列数，这些数有序排列的，可以通过下标获取对应值，通常⽤粗体⼩写字母表⽰：x ∈ Rn ，它表⽰元素取实数，且有 n
个元素，第⼀个元素表⽰为：x1。将向量写成列向量的形式：
x =

 x1 x2 · · ·
xn

 (1)
有时需要向量的⼦集，例如第 1, 3, 6 个元素，那么我们可以令集合 S = {1, 3, 6} ，然后⽤ xS 来表⽰这个⼦集。另外，我们⽤符号 - 表⽰集合的补
集：x−1 表⽰除 x1 外 x 中的所有元素，x−S 表⽰除 x1, x3, x6 外 x 中的所有元素。
3. 矩阵 (Matrix): 表⽰⼀个二维数组，每个元素的下标由两个数字确定，通常⽤⼤写粗体字母表⽰：A ∈ Rm×n ，它表⽰元素取实数的 m ⾏ n 列
矩阵，其元素可以表⽰为：A1,1, Am,n。我们⽤ : 表⽰矩阵的⼀⾏或者⼀列：Ai,: 为第 i ⾏，A:,j 为第 j 列。
矩阵可以写成这样的形式： [
A1,1 A1,2
A2,1 A2,2
]
(2)
有时我们需要对矩阵进⾏逐元素操作，如将函数 f 应⽤到 A 的所有元素上，此时我们⽤ f (A)i,j 表⽰。
4. 张量 (Tensor): 超过二维的数组，我们⽤ A 表⽰张量，Ai,j,k 表⽰其元素（三维张量情况下）。
[1]: import numpy as np
[2]: # 标量
s = 5
# 向量
v = np.array([1,2])
# 矩阵
m = np.array([[1,2], [3,4]])
# 张量
t = np.array([
[[1,2,3],[4,5,6],[7,8,9]],
[[11,12,13],[14,15,16],[17,18,19]],
[[21,22,23],[24,25,26],[27,28,29]],
])
print("标量: " + str(s))
print("向量: " + str(v))
print("矩阵: " + str(m))
print("张量: " + str(t))
标量: 5
向量: [1 2]
矩阵: [[1 2]
[3 4]]
张量: [[[ 1 2 3]
[ 4 5 6]
[ 7 8 9]]
[[11 12 13]
[14 15 16]
[17 18 19]]
1

### 来源：`AI Basics/DeepLearning-master/3 概率与信息论.pdf`（sha `714d02f784df`）· 第1页

概率与信息论
朱明超
Email: deityrayleigh@gmail.com
Github: github.com/MingchaoZhu/DeepLearning
1 概率
1.1 概率与随机变量
• 频率学派概率 (Frequentist Probability)：认为概率和事件发⽣的频率相关。
• 贝叶斯学派概率 (Bayesian Probability)：认为概率是对某件事发⽣的确定程度，可以理解成是确信的程度。
• 随机变量 (Random Variable)：⼀个可能随机取不同值的变量。例如：抛掷⼀枚硬币，出现正⾯或者反⾯的结果。
1.2 概率分布
1.2.1 概率质量函数
概率质量函数 (Probability Mass Function)：对于离散型变量，我们先定义⼀个随机变量，然后⽤ ~ 符号来说明它遵循的分布：x ∼ P (x) ，函
数 P 是随机变量 x 的 PMF。
例如, 考虑⼀个离散型 x 有 k 个不同的值，我们可以假设 x 是均匀分布的 (也就是将它的每个值视为等可能的)，通过将它的 PMF 设为：
P (x = xi) = 1 k (1)
对于所有的 i 都成⽴。
1.2.2 概率密度函数
当研究的对象是连续型时，我们可以引⼊同样的概念。如果⼀个函数 p 是概率密度函数 (Probability Density Function)：
• 分布满⾜⾮负性条件：∀x ∈ x, p (x) ≥ 0
• 分布满⾜归⼀化条件：
∫ ∞
−∞
p (x) dx = 1
例如在 (a, b) 上的均匀分布：
U (x; a, b) = 111ab(x) b−a
这⾥ 111ab(x) 表⽰在 (a, b) 内为 1，否则为 0。
1.2.3 累积分布函数
累积分布函数 (Cummulative Distribution Function) 表⽰对⼩于 x 的概率的积分：
CDF (x) =
∫ x
−∞
p(t) dt (2)
[21]: import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import uniform
%matplotlib inline
[22]: # 生成样本
fig, ax = plt.subplots(1, 1)
r = uniform.rvs(loc=0, scale=1, size=1000)
ax.hist(r, density=True, histtype='stepfilled', alpha=0.5)
# 均匀分布 pdf
x = np.linspace(uniform.ppf(0.01), uniform.ppf(0.99), 100)
ax.plot(x, uniform.pdf(x), 'r-', lw=5, alpha=0.8, label='uniform pdf')
[22]: [<matplotlib.lines.Line2D at 0x118521b38>]
1

### 来源：`AI Basics/DeepLearning-master/4 数值计算.pdf`（sha `cb113fb558f9`）· 第1页

数值计算
朱明超
Email: deityrayleigh@gmail.com
Github: github.com/MingchaoZhu/DeepLearning
1 上溢和下溢
下溢（Underflow）：当接近零的数被四舍五⼊为零时发⽣下溢。
上溢（Overflow）：当⼤量级的数被近似为 ∞ 或 −∞ 时发⽣上溢。
必须对上溢和下溢进⾏数值稳定的⼀个例⼦是 softmax 函数。softmax 函数经常⽤于预测与范畴分布相关联的概率，定义为:
softmax(x)i = exp(xi)∑n
j=1 exp(xj ) (1)
[1]: import numpy as np
import numpy.linalg as la
[2]: x = np.array([1e7, 1e8, 2e5, 2e7])
y = np.exp(x)/sum(np.exp(x))
print("上溢：", y)
x = x - np.max(x) # 减去最大值
y = np.exp(x)/sum(np.exp(x))
print("上溢处理：", y)
上溢： [nan nan nan nan]
上溢处理： [0. 1. 0. 0.]
[3]: x = np.array([-1e10, -1e9, -2e10, -1e10])
y = np.exp(x)/sum(np.exp(x))
print("下溢：", y)
x = x - np.max(x) # 减去最大值
y = np.exp(x)/sum(np.exp(x))
print("下溢处理：", y)
print("log softmax(x):", np.log(y))
# 对 log softmax 下溢的处理：
def logsoftmax(x):
y = x - np.log(sum(np.exp(x)))
return y
print("logsoftmax(x):", logsoftmax(x))
下溢： [nan nan nan nan]
下溢处理： [0. 1. 0. 0.]
log softmax(x): [-inf 0. -inf -inf]
logsoftmax(x): [-9.0e+09 0.0e+00 -1.9e+10 -9.0e+09]
2 优化方法
2.1 梯度下降法
梯度下降法 (Gradient Descent) 或最速下降法 (Method of Steepest Descent) 的⽬标函数是最⼩化具有多维输⼊的函数：f : Rn → R。梯度下
降法建议新的点为：
x′ = x − ϵ∇xf (x) (2)
其中 ϵ 为学习率 (learning rate)，是⼀个确定步长⼤⼩的正标量。
1

### 来源：`AI Basics/DeepLearning-master/5 机器学习基础.pdf`（sha `092657597e32`）· 第1页

机器学习基础
朱明超
Email: deityrayleigh@gmail.com
Github: github.com/MingchaoZhu/DeepLearning
1 学习算法
机器学习算法描述⼀种能够从数据中学习的算法。学习指对于某类任务 T，为其定义性能度量 P，⼀个计算机程序被认为可以从经验 E 中学习是指：
通过经验 E 改进后，它在任务 T 上的性能度量 P 有所提高。
任务 T：机器学习任务定义为机器学习系统应该如何处理样本（Example）。例如，识别⼿写体数字识别的任务为：通过将输⼊的图⽚处理后，输出
该图⽚对应的数字（分类）。样本是量化的特征（Feature）的集合，⽤向量 x ∈ Rn 表⽰，其中向量的每个元素 xi 是⼀个特征。例如⼀张图⽚的特
征就是这张图⽚⾥的像素点的值。
性能度量 P：为了评估机器学习的优劣，需要对算法的输出结果进⾏定量的衡量分析，这就需要合适的性能度量指标。
指标 说明
True Positive TP 将正样本预测为正例数⽬
True Negative TN 将负样本预测为负例数⽬
False Positive FP 将负样本预测为正例数⽬
False Negative FN 将正样本预测为负例数⽬
• 针对分类任务 (详细描述见第⼗⼀章)：
– 准确率 (Accuracy)：acc = TP+TN TP+TN+FP+FN 。
– 错误率 (Error-rate)：err = 1 − acc
– 精度 (Precision)：P = TP TP+FP
– 召回率 (Recall)：R = TP TP+FN
– F1 值：F1 = 2PR P+R
• 针对回归任务：距离误差
经验 E：根据经验 E 的不同，机器学习算法可以分为：⽆监督 (Unsupervised) 算法和监督 (Supervised) 算法。
• 监督学习算法 (Supervised Learning)：训练集的数据中包含样本特征和标签值，常见的分类和回归算法都是有监督的学习算法。
• ⽆监督学习算法 (Unsupervised Learning)：训练集的数据中只包含样本特征，算法需要从中学习出特征中隐藏的结构化特征，聚类、密度
估计等都是⽆监督的学习算法。
1.1 举例：线性回归
线性回归（Linear Regression）的⽬标：获得⼀个函数 f ，满⾜ f (x) = ˆy，其中 x ∈ Rn, ˆy ∈ R，使得 ˆy 接近于真实的标签 y。
我们定义线性回归的输出为：
f (x) = w⊤x (1)
其中 w ∈ Rn 是我们需要学习的参数 (Parameter)。
在线性回归中，对任务 T 的定义：通过输出 ˆy = w⊤x，从 x 预测 y。
性能度量 P 的定义：假设测试集的特征和标签分别⽤ X (test) 和 y(test) 表⽰。可以采⽤的性能度量⽅式是均⽅误差（Mean Squared Error），如果
ˆy(test) 表⽰模型在测试集上的预测值，那么均⽅误差公式为：
MSEtest = 1 m ∑ i ( ˆy(test) − y(test))2 i = 1 m || ˆy(test) − y(test)||2 2 (2)
为了构建⼀个机器学习算法，需要设计⼀个算法，通过观察训练集 (X (train), y(train)) 获得经验，改进权重 w 以减少 MSEtest。⼀种直观的⽅式是
1

