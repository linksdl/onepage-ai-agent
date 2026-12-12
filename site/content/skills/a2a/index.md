+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "A2A"
skill_id = "a2a"
level = "高阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "Agent Card 发现与签名、跨 Agent 委托、Task 八态生命周期（中断等待/主动拒绝）、Message/Artifact 分离、与 MCP 分工（协作 vs 工具使用）"
math = false
source = "sources/content/skills/a2a.md"
+++

# A2A

> **等级**：高阶 ｜ **子领域**：工具与协议 ｜ **技能 ID**：`a2a`

## 技能概述

Agent Card 发现与签名、跨 Agent 委托、Task 八态生命周期（中断等待/主动拒绝）、Message/Artifact 分离、与 MCP 分工（协作 vs 工具使用）

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| PhyAI-shenlan/41-工业级 RAG系统与Agent应用开发实践 | 37第5讲课件 MCP入门与Agent协议_学员版.pdf | PDF |
| Learning/AI-Agents-in-Depth-zh-CN.pdf | AI-Agents-in-Depth-zh-CN.pdf | PDF |
| LLMs/llm-cookbook | 7. 代理 Agent.md | MD |
| LLMs/llm-cookbook | 3. 用一个简单的界面完成NLP任务 NLP tasks with a simple interface.ipynb | IPYNB |
| LLMs/LLMs | 55-大模型（LLMs）agent 面.pdf | PDF |
| AI Basics/动手学强化学习 | AVID Learning Multi-Stage Tasks viaPixel-Level Translation of Human Videos.pdf | PDF |
| AI Basics/动手学强化学习 | 基于GPR和深度强化学习的分层人机协作控制_金哲豪.caj | CAJ |
| AI Basics/动手学机器学习 | ex5.pdf | PDF |

## 学习路径

结合上表本地课程与论文实战，按「高阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`Learning/LLMs-Git/happy-llm-main/docs/chapter5/第五章 动手搭建大模型.md`（sha `bf72347f83ce`）· 5.1.5 LLaMA2 Decoder Layer

到这里，我们已经实现了`LLaMA2`模型的`Attention`模块和`MLP`模块，接下来我们就可以构建`LLaMA2`的`Decoder Layer`了。

```python
class DecoderLayer(nn.Module):
    def __init__(self, layer_id: int, args: ModelConfig):
        super().__init__()
        # 定义多头注意力的头数
        self.n_heads = args.n_heads
        # 定义输入维度
        self.dim = args.dim
        # 定义每个头的维度，等于输入维度除以头数
        self.head_dim = args.dim // args.n_heads
        # 定义LLaMA2Attention对象，用于进行多头注意力计算
        self.attention = Attention(args)
        # 定义LLaMAMLP对象，用于进行前馈神经网络计算
        self.feed_forward = MLP(
            dim=args.dim,
            hidden_dim=args.hidden_dim,
            multiple_of=args.multiple_of,
            dropout=args.dropout,
        )
        # 定义层的ID
        self.layer_id = layer_id
        # 定义注意力计算的归一化层
        self.attention_norm = RMSNorm(args.dim, eps=args.norm_eps)
        # 定义前馈神经网络计算的归一化层
        self.ffn_norm = RMSNorm(args.dim, eps=args.norm_eps)

    def forward(self, x, freqs_cos, freqs_sin):
        # 前向传播函数
        # 首先，输入x经过注意力归一化层，然后进行注意力计算，结果与输入x相加得到h
        # 然后，h经过前馈神经网络归一化层，然后进行前馈神经网络计算，结果与h相加得到输出
        h = x + self.attention.forward(self.attention_norm(x), freqs_cos, freqs_sin)
        out = h + self.feed_forward.forward(self.ffn_norm(h))
        return out
```

`DecoderLayer`就是把我们上面完成的`Attention`模块和`MLP`模块组合在一起，实现了一个完整的`Transformer`模块。

同样大家可以使用下面的代码来对`DecoderLayer`模块进行测试，可以看到代码最终输出的形状为`torch.Size([1, 50, 768])`，与我们输入的形状一致，说明模块的实现是正确的。

```python
# 创建LLaMADecoderLayer实例
decoderlayer = DecoderLayer(0, 

### 来源：`PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok/具身大小脑算法综述/具身多模态大模型/Exploring Embodied Multimodal Large Models Development, Datasets, and Future Directions.pdf`（sha `86b92f501889`）· 第13页

R
Perception Navigation Interaction
Move
Data
Input
New Observation
Action
Instruction
My game controller
is on the table in
the Break room.
Could you please
go and get it for me?
Object: Game controller
Location: Break room
Sublocation: Sofa,  Table
Simulation
Real world
RGB
Image
Point
Cloud
Realsense D435i
LIVOX Mid 360
Geometric
Goal
Semantic
Goal
Dynamic
Goal
Human-Robot
Multi-Agent
Robot-Environment
Human-Robot-Environment
Figure 3: Full Task Stacks for Embodied Agents. Various embodied intelligent agents,
including robot dogs, humanoid robots, and other types of intelligent systems, rely on a
range of sensors, such as cameras, LiDAR, and other sensing technologies, to perceive their
environment. These agents then perform specific tasks, usually guided by human voice
or language commands. Task execution typically involves three key modules: perception,
navigation, and interaction. The datasets and large models required for these modules
can be collected and trained using either simulators or real-world scenarios. During task
execution, the agent interacts with its environment to gather the necessary information.
are usually designed to perform various tasks, such as perception, navigation
and interaction, etc.
3.1. Embodied Perception
Different from using traditional neural network methods or large mod-
els to identify objects, according to the definition of embodied intelligence,
embodied agents have the ability to interact with and move in the physical
world. This req

### 来源：`AI Basics/动手学强化学习/DeepLearning-master/DeepLearning-master/Books/Imitation Learning/1810.06339.pdf`（sha `e0a07e4b12db`）· 第3页

7 Exploration vs. Exploitation 42
8 Representation 46
8.1 Classics . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 46
8.2 Neural Networks . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 48
8.3 Knowledge and Reasoning . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 49
Part II: Important Mechanisms 53
9 Attention and Memory 54
10 Unsupervised Learning 56
11 Hierarchical RL 59
12 Multi-Agent RL 62
13 Relational RL 66
14 Learning to Learn 68
14.1 Few/One/Zero-Shot Learning . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 69
14.2 Transfer/Multi-task Learning . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 70
14.3 Learning to Optimize . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 71
14.4 Learning Reinforcement Learn . . . . . . . . . . . . . . . . . . . . . . . . . . . . 71
14.5 Learning Combinatorial Optimization . . . . . . . . . . . . . . . . . . . . . . . . 72
14.6 AutoML . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 73
Part III: Applications 75
15 Games 76
15.1 Board Games . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 76
15.2 Card Games . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 80
15.3 Video Games . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 81
16 Robotics 82
16.1 Sim-to-Real . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 

### 来源：`PhyAIs/20250215-视觉语言导航！VLN算法与实战课程（视频+答疑）/第2章. VLN基准与仿真环境(3小节)/2_基准介绍和仿真.pdf`（sha `a07f34a3f3df`）· 第24页

REVERIE www.zdjszx.com
具身智能之心
What is REVERIE?
• Goal: Train AI agents to find and point to objects in 3D homes using high-level language
instructions (e.g., “Bring me the cushion near the sofa”).
Key Features
1.Two Tasks in One:
1. Navigate to the target room.
2. Identify the correct object using a bounding box.
2.Real-World Complexity:
1. Objects are not visible at the start.
2. Instructions are short and practical (no step-by-step directions).
3.Dataset:
1. 21,702 instructions in 86 real 3D homes.
2. 4,140 objects (489 categories like chairs, lamps, etc.).
3. Split into train, validation (seen/unseen), and hidden test.
Success Rules
• Correct Object: Select the right bounding box.
• Within 3 Meters: Agent must be near the target.
• One Guess Only: Agent can’t try multiple times.

### 来源：`AI Basics/动手学强化学习/DeepLearning-master/DeepLearning-master/Papers/Deep RL/drl_robotics/drl_grasp/1709.06009.pdf`（sha `43f1f5a74390`）· 第1页

Revisiting the Arcade Learning Environment:
Evaluation Protocols and Open Problems for General Agents
Marlos C. Machado machado@ualberta.ca
University of Alberta, Edmonton, Canada
Marc G. Bellemare bellemare@google.com
Google Brain, Montr´eal, Canada†
Erik Talvitie erik.talvitie@fandm.edu
Franklin & Marshall College, Lancaster, USA
Joel Veness aixi@google.com
DeepMind, London, United Kingdom
Matthew Hausknecht matthew.hausknecht@microsoft.com
Microsoft Research, Redmond, USA
Michael Bowling mbowling@ualberta.ca
University of Alberta, Edmonton, Canada
DeepMind, Edmonton, Canada
Abstract
The Arcade Learning Environment (ALE) is an evaluation platform that poses the
challenge of building AI agents with general competency across dozens of Atari 2600 games.
It supports a variety of diﬀerent problem settings and it has been receiving increasing
attention from the scientiﬁc community, leading to some high-proﬁle success stories such as
the much publicized Deep Q-Networks (DQN). In this article we take a big picture look at
how the ALE is being used by the research community. We show how diverse the evaluation
methodologies in the ALE have become with time, and highlight some key concerns when
evaluating agents in the ALE. We use this discussion to present some methodological best
practices and provide new benchmark results using these best practices. To further the
progress in the ﬁeld, we introduce a new version of the ALE that supports multiple game
modes and provides a form of st

