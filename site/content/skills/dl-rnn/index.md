+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "循环神经网络"
skill_id = "dl-rnn"
level = "基础"
status = "learning"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "RNN/LSTM/GRU、序列建模、梯度消失与截断 BPTT"
math = false
source = "sources/content/skills/dl-rnn.md"
+++

# 循环神经网络

> **等级**：基础 ｜ **子领域**：深度学习 ｜ **技能 ID**：`dl-rnn`

## 技能概述

RNN/LSTM/GRU、序列建模、梯度消失与截断 BPTT

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AI Basics/动手学深度学习 | 第六章_循环神经网络(RNN).md | MD |
| AI Basics/动手学深度学习 | modify_log.txt | TXT |
| AI Basics/DeepLearning-500-questions | 第六章_循环神经网络(RNN).md | MD |
| AI Basics/DeepLearning-500-questions | modify_log.txt | TXT |
| AI Basics/动手学强化学习 | From Virtual Demonstration to Real-World using LSTM and MDN.pdf | PDF |
| AI Basics/动手学机器学习 | output_20_0.pdf | PDF |
| AI Basics/动手学机器学习 | 10 循环神经网络.ipynb | IPYNB |
| PhyAI-shenlan/17-吴恩达机器人学习课件 | Improvise+a+Jazz+Solo+with+an+LSTM+Network+-+v1-finished.ipynb | IPYNB |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- ​ 时间序列数据是指在不同时间点上收集到的数据，这类数据反映了某一事物、现象等随时间的变化状态或程度。
- 一般的神经网络，在训练数据足够、算法模型优越的情况下，给定特定的x，就能得到期望y。
- 其一般处理单个的输入，前一个输入和后一个输入完全无关，但实际应用中，某些任务需要能够更好的处理序列的信息，即前面的输入和后面的输入是有关系的。
- ​ 当我们在理解一句话意思时，孤立的理解这句话的每个词不足以理解整体意思，我们通常需要处理这些词连接起来的整个序列； 当我们处理视频的时候，我们也不能只单独的去分析每一帧，而要分析这些帧连接起来的整个序列。
- 为了解决一些这样类似的问题，能够更好的处理序列的信息，RNN就由此诞生了。
- ​ 在进一步了解RNN之前，先给出最基本的单层网络结构，输入是`$x$`，经过变换`Wx+b`和激活函数`f`得到输出`y`：
- ​ 在实际应用中，我们还会遇到很多序列形的数据，如：
- x1可以看做是第一个单词，x2可以看做是第二个单词，依次类推。
- 此时，x1、x2、x3……是每帧的声音信号。
- 前面介绍了诸如此类的序列数据用原始的神经网络难以建模，基于此，RNN引入了隐状态$h$（hidden state），$h​$可对序列数据提取特征，接着再转换为输出。
- 注：图中的圆圈表示向量，箭头表示对向量做变换。
- RNN中，每个步骤使用的参数`$U,W,b$`​相同，`$h_2$`的计算方式和`$h_1​$`类似，其计算结果如下：
- 计算$h_3$,$h_4​$也相似，可得：
- 接下来，计算RNN的输出$y_1$，采用$Softmax$作为激活函数，根据$y_n=f(Wx+b)$，得$y_1​$:
- 使用和$y_1​$相同的参数$V,c​$，得到$y_1,y_2,y_3,y_4​$的输出结构：
- 以上即为最经典的RNN结构，其输入为$x_1,x_2,x_3,x_4$，输出为$y_1,y_2,y_3,y_4$，当然实际中最大值为$y_n$，这里为了便于理解和展示，只计算4个输入和输出。

## 学习路径

结合上表本地课程与论文实战，按「基础」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AI Basics/DeepLearning-master/DL中文.pdf`（sha `66b0422bf08a`）· 第9页

目录 ix
第九章 卷积网络 281
9.1 卷积运算 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 282
9.2 动机 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 285
9.3 池化 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 290
9.4 卷积与池化作为一种无限强的先验 . . . . . . . . . . . . . . . 295
9.5 基本卷积函数的变体 . . . . . . . . . . . . . . . . . . . . . . . 296
9.6 结构化输出 . . . . . . . . . . . . . . . . . . . . . . . . . . . . 306
9.7 数据类型 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 307
9.8 高效的卷积算法 . . . . . . . . . . . . . . . . . . . . . . . . . . 309
9.9 随机或无监督的特征 . . . . . . . . . . . . . . . . . . . . . . . 310
9.10 卷积网络的神经科学基础 . . . . . . . . . . . . . . . . . . . . 311
9.11 卷积网络与深度学习的历史 . . . . . . . . . . . . . . . . . . . 317
第十章 序列建模：循环和递归网络 319
10.1 展开计算图 . . . . . . . . . . . . . . . . . . . . . . . . . . . . 320
10.2 循环神经网络 . . . . . . . . . . . . . . . . . . . . . . . . . . . 323
10.2.1 导师驱动过程和输出循环网络 . . . . . . . . . . . . . 326
10.2.2 计算循环神经网络的梯度 . . . . . . . . . . . . . . . 328
10.2.3 作为有向图模型的循环网络 . . . . . . . . . . . . . . 330
10.2.4 基于上下文的 RNN 序列建模 . . . . . . . . . . . . . 334
10.3 双向 RNN . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 336
10.4 基于编码-解码的序列到序列架构 . . . . . . . . . . . . . . . . 338
10.5 深度循环网络 . . . . . . . . . . . . . . . . . . . . . . . . . . . 340
10.6 递归神经网络 . . . . . . . . . . . . . . . . . . . . . . . . . . . 341
10.7 长期依赖的挑战 . . . . . . . . . . . . . . . . . . . . . . . . . . 343
10.8 回声状态网络 . . . . . . . . . . . . .

### 来源：`AI Basics/动手学强化学习/DeepLearning-master/DeepLearning-master/Papers/多智能体深度强化学习研究综述.pdf`（sha `d8a8604871f5`）· 第4页

函数：
( )
( ) ( )( )
, , , '
2
'
E
ma          ,'x ; ,' ;
i i s a r s
a i i
L
r Q s a Q s a

  
−
=
+−
(8)
在经验库机制和双网络结构的共同作用下，D
QN 有效解决了数据高相关性的问题, 提升了神经
网络更新效率和算法收敛效果，在实际应用中，D
QN 能够在多种策略游戏中战胜高水平人类玩家。
研究人员围绕 DQN 在多个方面也进行了改进和拓
展，如文献[15]采用双函数近似解决了过估计问题；
文献[16]利用优势函数（Advantage Function）将 Q
函数进行分解和整合，提升了动作输出的确定性；
文献[17]使用循环神经网络（Recurrent Neural Net
work: RNN）和长短时记忆单元（Long Short Tem
poral Memory: LSTM）代替传统的神经网络，强化
了算法应对不同环境的鲁棒性；文献[18]则优化了
DQN 的经验库机制，提高了算法训练的效率和效果。
2.2.2 基于策略梯度的方法
与以 DQN 为代表的 VB 方法相比，PG 方法具
有能够胜任连续且高维的动作空间的优点。其代表
算法为深度确定性策略梯度（Deep Deterministic P
olicy Gradient: DDPG）[19]。DDPG 基于演员评论
家（Actor-Critic: AC）框架[20]；在输入方面，其通
过在 Actor 网络引入随机噪声的方式产生探索策略；
在动作输出方面采用神经网络来拟合策略函数，并
直接输出动作以应对连续动作空间；在参数更新方
面，与 DQN 中直接参数复制的方法不同，该算法
采用缓慢更新参数的方法提升稳定性；DDPG 还引
入了批正则化（Batch Normalization）方法保证其
对多种任务的泛化能力。除了 DDPG 外，AC 框架
与 PG 方法相融合衍生出多种 DRL 算法，如使用多
CPU 线程进行分布式学习的异步优势演员评论家
（Asynchronous Advantage Actor-Critic:A3C）算法
[21]；增强策略梯度稳定性的信赖域策略优化（Trus
t Region Policy Optimization: TRPO）[22]和近端策
略优化（Proximal Policy Optimization: PPO）算法
[23]等。
DRL 的成功表明，RL 和神经网络的融合在单
智能体领域已较为普遍，并产生了大量成熟的算法，
这为 MDRL 的突破指明了方向并提供了开阔的思
路。
2.3 多智能体强化学习
与单智能体 RL 不同，多智能体强化学习（Mu
lti-agent Reinforcement Learning: MARL）遵循随
机博弈（Stochastic Game: SG）[24]过程。图 2 描述
了多智能体强化学习的基本框架。
环境
联合状态A
总回报R
联合动作A
智能体1
智能体2
智能体3
智能体n
状态s1
状态s2
状态s3
状态sn
动作a1
动作a2
动作a3
动作an
回报r1
回报r2
回报r3
回报rn

### 来源：`AI Basics/动手学强化学习/DeepLearning-master/DeepLearning-master/Papers/多智能体深度强化学习研究综述.pdf`（sha `d8a8604871f5`）· 第6页

介绍主流的 MDRL 方法并对每类方法的优缺点进
行比较。按照智能体之间的通联方式，大致将当前
的 MDRL 方法分为：无关联型、通信规则型、互相
协作型和建模学习型 4 大类。
3.1 无关联型
此类方法并不从算法创新本身入手，而是将单
智能体 DRL 算法直接扩展到多智能体环境中，每
个智能体独立的与环境进行交互并自发的形成行
为策略，互相之间不存在通信关联，其最初多用于
测试单智能体 DRL 方法在多智能体环境中的适应
性。
Tampuu[33]、Leibo[34]、Peysakhovich[35]等人最
早将 DQN 算法分别应用到 Atari 乒乓球游戏等多种
简单博弈场景中，他们在算法中引入了自博弈（Se
lf-play）[36]机制和两套不同的回报函数以保证算法
收敛，实验表明，DQN 算法在这些简单多智能体场
景中能够保证智能体之间的合作和竞争行为；Bans
al 等人[37]将 PPO 算法应用到竞争型多智能体模拟
环境 MuJoCo 中，他们引入了探索回报 (Exploratio
n Rewards)[38]和对手采样（Opponent Sampling）[3
9]两种技术保证智能体形成自发性对抗策略，探索
回报引导智能体在训练的前期学习到非对抗性的
策略，以增加学习策略的维度；对手采样则引导智
能体同时对新旧两种对手智能体进行采样，以增加
学习策略的广度；Raghu 等人[40]则尝试使用 DQN、
A3C、PPO 等多种单智能体 DRL 算法解决了双人零
和博弈问题，实验结果表明算法可以根据博弈问题
的难易程度形成不同的行为策略；Gupta 等人[41]将
DQN、TRPO 、DDPG 等算法与循环神经网络相结
合，应用到多智能体环境中，为了提升算法在多智
能体环境中的可扩展性，他们引入了参数共享和课
程学习机制，算法在多种场景中都取得了不错的效
果。由于无关联型方法属于早期对多智能体学习环
境的勇敢尝试，国内研究团队相对来说较为滞后，
理论和实验贡献较为有限。表 2 总结分析了无关联
型方法。
表 2  无关联型方法总结分析
研究者 完成工作 性能特点
Tampuu/Leibo/Pe
ysakhovich
将 DQN 等算法应用
到简单游戏场景中

### 来源：`AI Basics/动手学强化学习/DeepLearning-master/DeepLearning-master/Papers/多智能体深度强化学习研究综述.pdf`（sha `d8a8604871f5`）· 第7页

完全观测环境（详见 4.2 节）。
强化互学习（Reinforced Inter-agent Learning:
RIAL）[42]和差分互学习（Differentiable Inter-Agen
t Learning: DIAL）[42]是比较有代表性的通信规则
型算法，它们遵循集中训练分散执行框架（详见 3.
3.2 节），都使用中心化的 Q 网络在智能体之间进行
信息传递，该网络的输出不仅包含 Q 值，还包括在
智能体之间交互的信息，其中 RIAL 使用双网络结
构分别输出动作和离散信息以降低动作空间的维
度，而 DIAL 则建立了专门的通信通道实现了信息
端到端的双向传递，相比 RIAL，DIAL 在通信效率
上更具优势。
RIAL 和 DIAL 算法只能传递离散化的信息，这
就限制了智能体之间通信的信息量和实时度。为了
解决这一问题，Sukhbaatar 等人提出了通信网（Co
mmNet）算法[43]，该算法在智能体之间构建了一个
具备传输连续信息能力的通信通道，它确保环境中
任何一个智能体都可以实时传递信息，该通信机制
具有两个显著特点：1.每个时间步都允许所有的智
能体自由通信；2.采用广播的方式进行信息传递，
智能体可以根据需求选择接受信息的范围。这样每
个智能体都可以根据需要选择和了解环境的全局
信息。实验表明，CommNet 在合作型非完全观测（详
见 4.2 节）环境中的表现优于多种无通信算法和基
线算法。
国内对于通信规则型的 MDRL 研究也取得了
不小的进展，其中最著名的有阿里巴巴团队提出的
多智能体双向协同网络（Bidirectionally-coordinated
 Nets: BiCNet）[44]，该方法旨在完成即时策略类游
戏星际争霸 2 中的微观管理任务，即实现对低级别、
短时间交战环境中己方的单位控制。算法基于 AC
框架和双向循环神经网络（Bidirectional Recurrent
Neural Network: Bi-RNN）, 前者使得每个智能体
在独立做出行动决策的同时又能与其他智能体共
享信息，后者不仅可以保证智能体之间连续互相通
信，还可以存储本地信息。该方法的核心思路是将
复杂的交战过程简化为双人零和博弈问题，由以下
元组表示：
     ( )1 1 1, , , ,
N M N M
i i ii i iS A B T R
+
= = =
(15)
其中 S 为所有智能体共享的全局状态，M、N
和 A、B 分别为敌对双方智能体的数量和动作空间，
全局状态转移概率为：
:
NM
T S A B S  →
(16)
第 i 个智能体收到的环境回报为：
𝑅𝑖: 𝑆 × 𝐴𝑁 × 𝐵𝑀 → R(17)
其中一方的全局回报函数为：
( ) ( ) ( )
11
11, , , , , , N M N tt ji
j N i
r s a b R s a b R s a b
MN
+
= + =
=  − 
(18)
对于敌我双方智能体来说，学习目标分别为最
大化和最小化这一全局期望累计回报，二者遵循 M
inimax 原则，最优 Q 值可表示为：
( ) ( )
( ) ( )( )
, , , ,
               max min ', ' , '
Q s a b r s a b
Q s a s b s 


=
+
(19)
算法假设敌方策略不变，SG 过程可被简化为
MDP 过程进行求解：
( ) ( ) ( )( ), , m ax ',

### 来源：`AI Basics/动手学自然语言处理/Hands-on-NLP/第6章-语言模型.ipynb`（sha `b95796cddf7b`）· 第6章-语言模型

```python
"""
部分代码参考了GitHub项目d2l-ai/d2l-zh的思路
（Copyright (c) 2022 Aston Zhang, Zachary C. Lipton,
Mu Li, and Alexander J. Smola, Apache-2.0 License（见附录））
"""
import torch
from torch import nn
import torch.nn.functional as F

# 定义一个正态分布的函数用于初始化参数
def normal(shape):
    return torch.randn(size=shape) * 0.01

class RNN(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(RNN, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        # 将输入与隐状态分别经过线性变化后相加
        self.W_xh = nn.Parameter(normal((input_size, hidden_size)))
        self.W_hh = nn.Parameter(normal((hidden_size, hidden_size)))
        self.b_h = nn.Parameter(torch.zeros(hidden_size))

    def init_rnn_state(self, batch_size, hidden_size):
        return (torch.zeros((batch_size, hidden_size), dtype=torch.float),)

    def forward(self, inputs, states):
        seq_len, batch_size, _ = inputs.shape
        hidden_state, = states
        hiddens = []
        for step in range(seq_len):
            # 输入hidden_state与inputs经过线性变换后相加，
            # 输出的hidden_state也是下一时刻输入的hidden_state
            xh = torch.mm(inputs[step], self.W_xh)
            hh = torch.mm(hidden_state, self.W_hh)
            hidden_state = xh + hh + self.b_h
            hidden_state = torch.tanh(hidden_state)
            hiddens.append(hidden_state)
        # 返回所有时刻的hidden_state: seq_len * batch_size * hidden_size
        # 以及最后时刻的hidden_state（可能用于后续输入）:
        # batch_size * hidden_size

