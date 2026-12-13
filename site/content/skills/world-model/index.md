+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "世界模型"
skill_id = "world-model"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-14"
updated_at = "2026-12-14 00:09"
version = 14
description = "世界模型：视频生成式场景合成与隐式规划，自驾与具身通用，扩散/自回归两条路线。"
math = true
+++

# 世界模型

> **等级**：高阶 ｜ **子领域**：端到端与学习范式 ｜ **技能 ID**：`world-model`

## 技能概述

世界模型学习环境如何随时间变化，并在内部模拟"如果采取某个动作，未来会怎样"。在自驾与具身智能中，它既可以用于生成式场景合成，也可以作为隐式规划器：模型根据候选动作 rollout 未来，选择结果更好的动作。主流实现有扩散式和自回归两条路线，前者擅长连续视频/状态生成，后者便于统一 token 建模和长序列推理。

主线：**观测编码 → 动作条件化 → 未来生成/状态预测 → 候选评估 → 隐式规划**。

```mermaid
flowchart TD
    A[当前观测与历史] --> B[世界模型编码器]
    B --> C{生成路线}
    C -->|扩散| D[Video DiT / Diffusion]
    C -->|自回归| E[Token Transformer]
    D --> F[未来视频/状态 rollout]
    E --> F
    G[候选动作] --> B
    F --> H[结果评分/规划]
    H --> I[执行动作]
```

## 核心机制

### 1. 模型目标

给定历史观测 $o_{\le t}$ 与动作 $a_t$，预测未来：
$$
\hat o_{t+1:t+H}=f_\theta(o_{\le t},a_{t:t+H})
$$

可以是像素/视频生成，也可以是 latent state 转移。评测重点不只是图像质量，还包括动作条件响应、状态预测误差和任务成功率。

### 2. 扩散路线

扩散世界模型通过去噪生成未来视频或 latent：
- 擅长连续、多模态未来。
- 能建模接触和视觉细节。
- 采样成本和长程漂移是主要问题。

Video DiT 类模型常把视频压缩到 token/latent，再用 diffusion transformer 生成。

### 3. 自回归路线

自回归模型把未来离散成 token 序列逐步预测：
- 与语言模型架构统一。
- 适合长程计划和符号化状态。
- 量化误差和误差累积更明显。

### 4. 隐式规划

世界模型可作为规划器：对每个候选动作 rollout 未来，用价值模型、规则或 verifier 评估，再选最优动作。它不同于显式规划器，不枚举完整符号状态空间，而是在 learned latent space 中搜索。

## 代码骨架

```python
def world_model_plan(world, obs, candidate_actions, scorer, horizon=8):
    best = None
    for actions in candidate_actions:
        future = world.rollout(obs, actions, horizon)
        score = scorer.score(future, actions)
        if best is None or score > best[0]:
            best = (score, actions)
    return best[1]
```

工程要点：
- rollout 误差随 horizon 累积，规划应使用短程和重锚定。
- 生成式世界模型必须验证物理一致性，不能只看画面。
- 候选动作数量受延迟限制。
- 输出动作仍需控制器与安全层。

## 对比表

| 维度 | 扩散世界模型 | 自回归世界模型 |
|---|---|---|
| 输出 | 视频/latent | token 序列 |
| 生成质量 | 高 | 中高 |
| 长程一致性 | 需控制漂移 | 误差累积明显 |
| 架构统一 | 中 | 高 |
| 规划适配 | 短程 rollout | token 搜索 |

## 面试追问链

- **Q：世界模型和视频生成模型的区别？** → 世界模型强调动作条件、状态转移和可规划性；视频生成主要追求视觉质量。
- **Q：世界模型如何用于规划？** → 对候选动作 rollout 未来，评估哪个未来更符合任务目标。
- **Q：扩散和自回归路线如何选？** → 看重连续视觉质量和多模态未来选扩散；看重统一 token 与长序列建模选自回归。
- **Q：世界模型为什么适合自驾？** → 可以预测他车/行人交互和不同驾驶动作的未来风险。
- **Q：世界模型为什么适合具身？** → 能模拟动作后果，减少真机试错。
- **Q：最大风险是什么？** → 预测看起来合理但物理上错误，导致规划基于幻觉。

<!-- course-full-migration:autodrive:世界模型与自动驾驶论文带读课程-745b3a10 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20240115-世界模型与自动驾驶论文带读课程（视频+答疑） · 第一讲

主  讲:树森
公众号:自动驾驶之心
World Models

公众号
B站
知识星球
视频号

主要内容
1 主讲人简介
2 WORLD MODELS方案举例
3 第一讲: WORLD MODELS
4 讨论与交流

主讲人介绍01

个人介绍
1.  博士毕业于北京某985高校
2.  在头部自动驾驶公司工作多年
3.  研究方向: 感知算法、轨迹预测、端到端自动驾驶、world model
自动驾驶之心
主讲: 树森

WORLD MODEL 方案
举例
02

Tesla: World Model
自动驾驶之心
参考:https://www.youtube.com/watch?v=6x-Xb_uT7ts

Wayve: World Model
自动驾驶之心
参考: https://wayve.ai/thinking/scaling-gaia-1/

Wayve: World Model
自动驾驶之心
参考: https://wayve.ai/thinking/scaling-gaia-1/

Wayve: World Model
自动驾驶之心
参考: https://wayve.ai/thinking/scaling-gaia-1/

Waabi: World Model
自动驾驶之心
参考: https://arxiv.org/pdf/2311.01017.pdf

Waabi: World Model
自动驾驶之心
参考: https://arxiv.org/pdf/2311.01017.pdf

毫末智行: DriveGPT
自动驾驶之心
参考: https://www.qbitai.com/2023/04/43643.html

MEGVII旷视: ADriver-I
自动驾驶之心
参考:https://arxiv.org/pdf/2311.13549.pdf

MEGVII旷视: ADriver-I
自动驾驶之心
参考:https://arxiv.org/pdf/2311.13549.pdf

其他最新的工作
自动驾驶之心
• DriveDreamer
• OccWorld
• DriveWM
• MUVO

总结
自动驾驶之心
• 无论是业界还是学界, 现在对于world model的研究都非常火热.
• World Model
• 能够生成图片、视频(单目, 多view)、Lidar、Occupancy ......
• 能够预测action、waypoints、
• 能够和LLM相结合
• 涉及的知识面比较宽
• CV、bev感知、Occupancy
• 多模态
• 轨迹预测
• GPT
• Diffusion
• LLM

第一讲: World Models03

WorldModels
自动驾驶之心
• 参考文献
• World Models. Arixv
• Recurrent World Models Facilitate Policy Evolution. 2018-NIPS
• Learning Latent Dynamics for Planning from Pixels. 2019-ICML
• Dream to control: Learning behaviors by latent imagination. 2020-ICLR
• Mastering Atari with discrete world models. 2021-ICLR
• 了解 world model的思想.
• 为理解后面一系列自动驾驶中的 world model 工作打下基础.
导学

WorldModels
自动驾驶之心

WorldModels
自动驾驶之心
1. 构建了一个生成式的神经网络模型(world model).
2. 这个world model可以以无监督的方式进行训练,学习关于环境的时空 latent
representations.
3. 以world model学到的表示作为输入, 可以学习用以解决具体任务的policy.
4. 除了能用真实的观测数据训练, 还能够完全在world model预测的梦想环境
中训练policy, 并可以把policy用于实际环境中
文章概括

什么是World Model?
• 人类根据感官感知到的事物来学习对
于世界的认识,我们做的决策和行动
都是基于这个认识.
• 为了处理日常生活中的大量信息, 大
脑会学习关于这些信息的抽象表示.
比如我们能够观察一个场景并记住其
抽象描述.
• 以球类运动为例, 球还没有来的时候,
其实我们已经可以判断出球可能会落
在哪里,并且也想好了要采取什么动作.
WorldModels

什么是World Model?
WorldModels

模型组件
WorldModels

V-Model
VAE
• 为了获取对于观测的latent representations /分布
WorldModels

M-Model
• 温度系数用来控制模型的不确定性.
• RNN & 隐式状态
WorldModels

C-Model
• 故意把C设计得简单, 是把负担往
前面的world model上放.
WorldModels

整体流程图
WorldModels

Car Racing 实验的效果
实验步骤 实验效果
WorldModels

效果demo.
WorldModels

有趣的发现
• 之前训练时是用真实的观测用V得到的z送
给C.
• 是否可以用M生成的z作为真实的观测送给
C呢?
WorldModels

Learning Inside of a Dream
这里训练C的输入zt是由M生成的.
WorldModels

总结
1. 构建了一个生成式的神经网络模型(world model)
2. 这个world model可以以无监督的方式进行训练,学习关于环境的时空 latent
representations.
3. 以world model学到的表示作为输入, 可以学习用以解决具体任务的policy.
4. 除了能用真实的观测数据训练, 还能够完全在world model预测的梦想环境中训
练policy, 并可以把policy用于实际环境中.
WorldModels

RSSM: (Recurrent state-space model)
From <Learning Latent Dynamics for Planning from Pixels>  PlaNet.
WorldModels

Dream to control: learning behaviors by latent imagination
• 回忆之前讲的工作, world model 可以在真实环境中训练, 想象环境中用, 也可以在
想象环境中训练, 在真实环境中用。
• DreamerV1就是探索完全在想象中训练学习behaviors[睡梦罗汉拳], 然后在实际环
境中用
• 贡献点
• 完全在latent imagination中学习behaviors.
• 性能在DeepMind Control Suite上的几个游戏中都取得了不错的效果.
WorldModels
https://danijar.com/project/dreamer/

Latent dynamics
• 主要分成三个模型
WorldModels

Dreamer的部件
WorldModels

World Model
WorldModels

利用训练好的world model 就可以做图片生成了.
WorldModels

学习预测动作
WorldModels

实际环境中使用
WorldModels

Dreamer总结
• 一种完全通过潜在想象力来学习行为的方法.
WorldModels

DreamerV2: Mastering Atari with discrete world models
• 通过一个离散的世界模型, 掌握了Atari这个任务 , 相当于DreamerV1在
具体任务上的应用.
https://danijar.com/project/dreamerv2/, https://github.com/danijar/dreamerv2
WorldModels

主要过程
WorldModels

讨论与交流04

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
获取更多硬核干货
公众号
知识星球
46

<!-- course-full-migration:autodrive:世界模型与自动驾驶论文带读课程-acd9792d -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20240115-世界模型与自动驾驶论文带读课程（视频+答疑） · 第二讲

主  讲:树森
公众号:自动驾驶之心
World Models 第二讲
SEM2: Enhance Sample Efficiency and Robustness of End-to-end Urban Autonomous Driving via Semantic Masked World Model

自动驾驶之心
全栈知识矩阵
自动驾驶之心,专注自动驾驶与
AI
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量
图文教程和
P
aper
分享
视频号
技术视频一站式分享

目录
1
2
3
4
题目&摘要解读
背景&相关工作
方法
实验
5 回顾、总结、思考

01 题目 & 摘要

题目&摘要
自动驾驶之心
之前工作问题
• 驾驶无关信息多
• 泛化性能不好
作者思考方向
• 抽取与驾驶相关信息
• 平衡训练数据分布

背景&相关工作02

背景&相关工作
自动驾驶之心
1. 介绍端到端自动驾驶及其优势
1. 人为干预的标准比较少,利于系统整体的优化
2. 从原始传感器输入直接到输出驾驶命令, 模型有可能变得更小
2. 端到端自动驾驶的两个挑战
1. 维度灾难
2. 泛化性能
3. 世界模型是如何在自动驾驶中起作用的
4. 提出作者的思考
1. 抽取驾驶相关的信息
2. 平衡数据分布
和驾驶无关的信息示例
和驾驶相关的信息示例

背景&相关工作
自动驾驶之心
1. 端到端自动驾驶
2. Latent World Model
• WorldModels
• PlaNet (RSSM)
• Dreamer V1 & V2
• SAC
• LVM (Dreamer)
传感器输入
NetWork
控制命令

方法03

方法&实验
自动驾驶之心
比较重要:
1. transition model (在没有观测情况下预测接下来状态分布)
2. Policy funtion  (学习behavior/action)

方法&实验
自动驾驶之心

方法&实验
自动驾驶之心
Representation Model: 可以理解为后验(有观测)
Transition predictor: 可以理解为先验

方法&实验
自动驾驶之心
KL loss是为了让先验与后验逼近

方法&实验
自动驾驶之心
Multi-Source Sampler

方法&实验
自动驾驶之心
Behavior Learning
时序差分算法:
• 一种用来估计一个poliicy的价值函数的方法
• 当前状态获得的回报 = 当前获得的奖励 + 下一个状态的价值估计(红色部分)
• 蓝色部分即时序差分误差
Actor-Critic算法

实验04

实验
自动驾驶之心
实验 Setup
1. CARLA 仿真器
2. Town3 (右图)
• 隧道
• 十字路口
• 环岛
• 转弯
3. 数据是10HZ. Action具体指的是throttle、steer
4. 输入image和lidar的大小都是128x128的.

实验
自动驾驶之心
Reward函数的定义
• 第一项指的是碰撞,如果发生了碰撞, 值取为-1, 可以看出来对于碰撞的惩罚是相当大的.
• 第二项指的是车辆往前的行驶速度, 这一项也合理,不然车停那里不动.
• 第三项是对速度的限制,如果速度过快,超过阈值8m/s 这项就为-1
• 第四项是对横向位置的限制,如果超过2米,基本上算跨车道了,这项也为-1
• 第五项是steering angle(弧度), 这个如果来回变动,说明可能在走S型.
• 第六项是加速度的限制, 它其实是个负的
• 第七项是CrossTrackError,是为了保持自车在路的中间.
• 最后-0.1 是为了使自车处于运动状态

实验结果
自动驾驶之心
Learning Curves and Evaluate Curves
1. SEM2在没有multi-source sampler的时候, 是好于DreamerV2的, 说明Semantic Mask的有效性
2. SEM2的multi-source sampler 确实有效

实验结果
自动驾驶之心
Evaluate in Different Weather
• SEM2在不同天气下的表现要比DreamerV2的效果好.
• Semantic mask 的方法确实有用,抽取到了对驾驶有用的信息.
• Multi-source sampler 的有效性.

回顾、总结、思考05

自动驾驶之心
回顾、总结、思考
SEM2的主要贡献
• 提出了Semantic mask的方法,能够使得网络更专注于提取对驾驶有用的信息;
• Multi-Source Sampler 能够缓解训练数据不平衡导致的泛化性不好的问题;
思考:
• 提取对驾驶有帮助的信息确实重要; 除了用Semantic Mask这种方式外,还有没有其他的方式?
• Semantic Mask这种方式固然有效,但是实际在用的时候,需要标注;
• Semantic Mask中的障碍物的类别是有限的,比如车、行人、骑车人、如果遇到未训过的类别
怎么办,比如前面卡车拉的猪掉下来了.

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
获取更多硬核干货
公众号
知识星球
自动驾驶与
AI
全栈技术学习
+
领域大咖交流
+
职位内推! 23

<!-- course-full-migration:autodrive:世界模型与自动驾驶论文带读课程-d0eec6eb -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20240115-世界模型与自动驾驶论文带读课程（视频+答疑） · 第三讲

主  讲:树森
公众号:自动驾驶之心
World Models 第三讲
FIERY: Future Instance Prediction in Bird’s-Eye View from Surround Monocular Cameras

自动驾驶之心
全栈知识矩阵
自动驾驶之心,专注自动驾驶与
AI
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量
图文教程和
P
aper
分享
视频号
技术视频一站式分享

目录
1
2
3
4
题目&摘要解读
背景&相关工作
方法
实验
5 回顾、总结、思考

01 题目 & 摘要

题目&摘要
自动驾驶之心
Motivation
advantage
Methods
• FIERY
• MILE
• GAIA-1

背景02.1

背景
自动驾驶之心
预测将来的重要性
引入BEV,说明基于
camera的优势
相比lidar
• 更精简
• 更便宜
• 能实现更高分辩率的视
觉识别系统

背景
自动驾驶之心
传感器前融合的重要性
融合的优势
本文的做法

背景
自动驾驶之心
传统做法
FIERY的优势
1. End-to-end
2. Only from camera
3. Using “future info”
4. Predicts multimodal future

背景
自动驾驶之心

相关工作02.2

相关工作
自动驾驶之心
BEV
Future prediction

相关工作
自动驾驶之心
LSS:  Lift, Splat, Shoot: Encoding Images from Arbitrary Camera Rigs by Implicitly
Unprojecting to 3D
针孔相机模型
深度

相关工作
自动驾驶之心
LSS:  Lift, Splat, Shoot: Encoding Images from Arbitrary Camera Rigs by Implicitly
Unprojecting to 3D
• 得到DxHxW个3D点
• HxWxDxC 维度的feature

相关工作
自动驾驶之心
OFT:Orthographic Feature Transform for Monocular 3D Object Detection

方法03

方法
自动驾驶之心
Model
Architecture

方法
自动驾驶之心
1.Lifting camera features to 3D
• 基于
刚才
介绍
的LSS
再看
这里
就比
较容
易了
2. Projecting to bird’s-eye view
• LSS会产生HxWxD个点,分布在空
间中,且对于每个点,有一个长
为C的feature
• 对任意一个grid(pillar), 将里面的
点对应的特征求和,作为这个grid
的特征.最终会得到HxW个
feature,每个维度为C.

方法&实验
自动驾驶之心
3. Learning a temporal representation
1. 把过去的feature变到当前时刻(用到自车motion信息)
2. 经过时空3D卷积 → 时空状态
3. 时空状态中隐含的有
• 其他车的运动信息

方法&实验
自动驾驶之心
4. Present and future distributions
• 之前讲的工作后验分布直接看到的是原始观测, 这
里是看到的label.

方法&实验
自动驾驶之心
5. Future prediction in bird’s-eye view

方法&实验
自动驾驶之心
6. Future instance segmentation and motion
• The instance centerness indicates the probability of finding an instance center (障碍物位置)
• The offset is a vector pointing to the center of the instance (障碍物的轮廓、size信息)
• The future flow  is a displacement vector field of the dynamic agents.   (当前时刻指向下一时刻.)

方法&实验
自动驾驶之心
7.losses

实验04

实验
自动驾驶之心
1. Dataset
• Nuscenes  & Lyft
2. Metrics

实验
自动驾驶之心
Training

实验结果
自动驾驶之心
• 不同的settings代表着不同大小的grid,
对应于图片的分辩率
• FIERY static 指的是H=0,就是说只预测当
前的instance segmentations.
• FIERY static就已经超越了上面的很多方
法, 这里面还超越了Fishing 用lidar的方
法
• 时序版本的,即最后一行, 达到了最好
的效果.

实验结果
自动驾驶之心
• 时序信息的加入能够
部分解决遮挡问题

实验结果
自动驾驶之心
• 更sharper
• 更准确

实验结果
自动驾驶之心
Future instance prediction
• Static model指的是只预测t时刻的结果, 然后把这个也作为future instance prediction. 即Static. 相当于认为环境没有动
• Extrapolation model是说可以利用历史的tracking的结果.
• No temporal context 相当于输入的都是xt
• No transformation. 相当于transform 是I 也就是相当于自车没有动.
• No future flow. 不预测future flow.
• No unrolling. 不迭代式地预测. 而是一起并行地预测所有.
• Uniform depth. 即用OFT模块.
• Deterministic. 即不用概率式建模.

实验结果
自动驾驶之心
Analysis
• No temporal 结果与 Staic 相当. 说明了没有时序信息
很难推断出其他agents的motion.
• 把历史都变换到当前桢是重要的. 因为如果不变换. 相
当于自车没有动. 这样不容易学到其他车的运动信息,
比如说上一时刻自车左边有一辆车, 下一时刻自车左
边仍有一辆车, 但是这两个车并不一定是一辆车.
• 预测将来状态是必要的. 因为上一时刻强依赖于当前
时刻, 所以迭代式地预测是更好的.
•   future motion flow 也是有用的. FIERY是第一个能够检
测出时序上一致的instance.
• Lift to 3D的方式. 预测深度要比一致的深度好.

实验结果
自动驾驶之心
Probabilistic modelling
• 问题本身就不是确定式的
• FIERY的效果更accurate 和 多样性
• M-Head: 预测M个futures, 训练时按
表现 给予loss不同的weight.
• Dropout是在 3D temporal layer里面
加了dropout. 相当于随机丢掉了一
些历史桢.

回顾、总结、思考05

总结
自动驾驶之心
• ST-P3 用到了这个工作的思想
• 最近sota的轨迹预测的方法也用了这种思想

效果展示
自动驾驶之心
超车

效果展示
自动驾驶之心
调头
• 预测的分布在不断地变化, 刚开始调头的概率分常低

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
获取更多硬核干货
公众号
知识星球
自动驾驶与
AI
全栈技术学习
+
领域大咖交流
+
职位内推! 37

<!-- course-full-migration:autodrive:世界模型与自动驾驶论文带读课程-f73d08d5 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20240115-世界模型与自动驾驶论文带读课程（视频+答疑） · 第四讲

主  讲:树森
公众号:自动驾驶之心
World Models 第四讲
MILE:Model-Based Imitation Learning for Urban Driving

自动驾驶之心
全栈知识矩阵
自动驾驶之心,专注自动驾驶与
AI
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量
图文教程和
P
aper
分享
视频号
技术视频一站式分享

目录
1
2
3
4
题目&摘要解读
背景&相关工作
方法
实验
5 回顾、总结、思考

01 题目 & 摘要

题目&摘要
自动驾驶之心
Motivation
advantage
Methods
• FIERY
• MILE
• GAIA-1
• 对环境的精确建
模有利用motion
planning
• Imiation Learning
• 3D-Geometry
• 不需要和环境交互
• CARLA上得分高
• 能预测多样的状态和动作
• Driving in imagination

背景02.1

背景
自动驾驶之心
• 人类通过观察和互动建立对世界的内部表征
• 估计场景变化的能力至关重要
对于world的”常识”使我们
在不熟悉的环境中也能够
有效地导航
从人类直觉出发, 解释为什
么这么做

背景
自动驾驶之心
提出MILE
• world model & driving policy
• 不需要 ground truth reward
• 不需要在线与环境交互
• 支持更高像素图片的输入

背景
自动驾驶之心
驾驶需要对环境几何有
很好的理解
• 输入图像
• 将3D几何作为 inductive bias
• 通过LSS lifting 再转成BEV
• 世界的演化用world model 建模
• world model 学到的 latent state
• Predict vehicle control
• Predict BEV segmentation

背景
自动驾驶之心
方法优点
• 基于 action-conditioned. 并没有假设其他agent和环境不受自身action的影响
• 基于states 和actions 能预测多种可能的futures
• Driving in imagination
• 泛化能力好
• Latent state的设计对于部署是友好的, 能够用一个state总结过去的观测,且更新起来方便

背景
自动驾驶之心

背景
自动驾驶之心
贡献
• 提出MILE
• 得分SOTA
• 效果惊艳

相关工作02.2

相关工作
自动驾驶之心
Imitation learning.
• 基于条件的模仿学习已被证明是学习端到端驾驶策略的一种成功方法,
可以部署在模拟器和真实城市驾驶场景。
• 然而,仅仅从视觉观察和专家轨迹中学习端到端驾驶policy 是困难的。
• 有几个工作试图通过模仿学习来克服这些困难。
• NEAT 还使用 BeV 语义分割来监督模型。
• LAV 不仅可以学习本车的行为,还可以学习场景中所有车辆的行
为,从而提高了采样效率。
• Roach 提出了一个在强化学习教练的监督下训练的智能体,它可
以拿到GT的信息
DriveAdapter 来优
化这种差异.

相关工作
自动驾驶之心
3D scene representation.
• 输入images
• LSS: 学习深度分布
• 从2d Lifting 到3d
• Bevformer: 不需要显式地预测深度
• 从3d 投到2d, 基于attention的方式

相关工作
自动驾驶之心
World models.
• World models
• PlaNet (RSSM)
• Dreamer V1 & V2
Trajectory forecasting.
• 轨迹预测一般不关心环境变化, 只预测agents未来的轨迹; 而
worldmodel不仅关注agents,也关注场景;
• 轨迹预测侧重于预测轨迹, 即预测问题, 不侧重如何基于环境
的变化学习 behaviors.

方法03

方法
自动驾驶之心
Model Architecture
• Inference model
• generative model

方法
自动驾驶之心
Probabilistic Generative Model

方法&实验
自动驾驶之心
Variational Inference

方法&实验
自动驾驶之心
Variational Inference

方法&实验
自动驾驶之心
Inference Network
1. Observation Encoder
1. Lifting image features to 3D.[LSS]
2. Pooling to Bev
3. Mapping to a 1D vector
4. Route map and speed
2.     Posterior Network

方法&实验
自动驾驶之心
Generative Network θ
• 先验分布和后验分布之间的 KL损失可以解释如下。给定
过去的状态 (ht−1, st−1),目标是预测下一个状态 st 的分
布。当我们对agent进行建模时,分解为(i)动作预测和
(ii)下一个状态预测。
• 先验分布匹配后验分布这种框架为了确保模型预测出的动
作和未来状态是和观测的环境保持一致的.
• 后验与先验的差异衡量的是在观测后验时从先验中丢失了
多少信息。
• 在训练收敛时,先验分布应该能够对专家数据集中的所有
动作状态转换进行建模。

方法&实验
自动驾驶之心
Imagining Future States and Actions
• 可解释性可以佐证预测的状态和动作是否正确.

实验04

实验
自动驾驶之心
1. Dataset

实验
自动驾驶之心
1. Training & Metrics

实验结果
自动驾驶之心
Driving Performance
• MILE 在所有指标上均优于之前的研究成果,与 LAV 相比,驾驶分数相对提高了 31%。
• 尽管某些方法可以访问其他的传感器信息,例如 LiDAR(TransFuser,LAV ),但MILE仅使用
了前置摄像头RGB 图像就表现了不错的性能。
• MILE几乎使 Roach(在同一数据集上训练)的累积奖励翻倍,并且接近专家的表现。

实验结果
自动驾驶之心
Ablation Studies—3D Geometry  & Probabilistic modelling
• No lifting 到3D. 性能明显下降
• 先验/后验 匹配的重要性
• 驾驶过程中的任意时刻存在着多种可能的合理的驾驶行为: 加减速,变道,跟车
• 确定式建模学习到的是教练的平均行为.这在一些情况下是不安全的,比如变道.
• Segmentation 对于性能的提升也挺多的. [SEM2 里面也证明了这一点,有利于模型专注于驾驶相
关信息的学习]

实验结果
自动驾驶之心
Fully Recurrent Inference in Closed-Loop Driving
• 模型可以通过循环更新进行部
署,与reset 模式方法的性能相
当.同时计算效率更高(从6.2Hz
到43.0Hz 快 7 倍)
• 向过去的潜在状态添加高斯噪
声  → 性能下降.
• 表明模型并不是简单地
丢弃过去所有的上下文
信息,而是积极地利用
它。

实验结果
自动驾驶之心
Long Horizon, Diverse Future Predictions
• 符
合
实
际
驾
驶
中
的
多
种
可
能
性

实验结果
自动驾驶之心
Latent State Dimension
• 在reset模式下,当latent state的维度增加时, 性能却下降. 说明了:
• 优化先验与后验的分布困难, 尤其是随着维度上升.
• 先验、后验分布是非平稳的,在训练过程中随着时间的推移而变化.
• 后验需要从新的观测图像中提取相关信息并将其合并到latent state中, 用于重建bev
及预测 action
• 先验必须预测与后验分布相匹配的转变.
• 在Fully Recurrent模式下, 当维度增加时, 与Reset模式的性能差异变得很大
• 前面提到, worldmodel其实学会了丢弃不再相关的历史信息,利用新的观测更新其内
部状态;
• 而维度增加时,效果明显不如Reset模式,说明此时worldmodel并没有学会这种能力

实验结果
自动驾驶之心
Driving in Imagination

实验结果
自动驾驶之心
Driving in Imagination
• 人们相信人类会建立一个内部的世界模型以便在其中导航。
由于他们感知到的信息流通常是不完整且嘈杂的,因此他们
的大脑通过想象来填补缺失的信息。
• 短暂的强光刺眼 (比如对向车道的大灯、迎着阳光)
• 短暂的模糊 (大雨)
• MILE可以做到在上述情况下准确地预测接下来的状态和
action.
• MILE 甚至可以在imagination中驾驶
• 实验表明世界模型的潜在状
态可以在观察模式和想象模
式之间无缝切换。
• 当无法进行观察时,可以通
过想象来预测潜在状态的演
变
• 在可以进行观察时通过图像
观察进行更新。

实验结果
自动驾驶之心
Driving in Imagination
• 想象30%的情况下Driving
Score都还没有怎么降
• 想象50%的情况下, BEV的预
测依然不错
• 表明可以做closed-loop环境
下control 车.

实验结果
自动驾驶之心
Image Resolution
原因正如猜测的一样,对于红灯和行人的检测效果随着输入像素的变小会下降.

实验结果
自动驾驶之心

实验结果
自动驾驶之心
训练时对观测的Dropout

回顾、总结、思考05

总结
自动驾驶之心
•  MILE:一种基于模型的城市驾驶模仿学习方法
• 该方法仅从offline专家驾驶数据中同时学习驾驶策略和世
界模型。【实际应用时可以利用海量的人驾老司机数据】
• 该方法利用几何作为inductive bias,输入高维图像,并在
CARLA 模拟器上达到了SOTA。
• MILE 可以预测多样化且合理的未来状态和行动,从而使
模型能够按照完全通过想象预测的计划进行驱动。
• Open problem: 如何从专家数据中推断出驾驶reward,因
为这将有助于在世界模型中进行明确的规划。
• 自监督: 摆脱标注的限制(在MILE中是BEV分割), 有利于数
据的scale.

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
获取更多硬核干货
公众号
知识星球
自动驾驶与
AI
全栈技术学习
+
领域大咖交流
+
职位内推! 41

<!-- course-full-migration:autodrive:世界模型与自动驾驶论文带读课程-244cf2cf -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20240115-世界模型与自动驾驶论文带读课程（视频+答疑） · 第五讲

主  讲:树森
公众号:自动驾驶之心
World Models 第五讲
GAIA-1: A Generative World Model for Autonomous Driving

自动驾驶之心
全栈知识矩阵
自动驾驶之心,专注自动驾驶与
AI
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量
图文教程和
P
aper
分享
视频号
技术视频一站式分享

目录
1
2
3
4
题目&摘要解读
背景
效果
方法&实验
5 回顾、总结、思考

01 题目 & 摘要

题目&摘要
自动驾驶之心
Motivation
应用
Methods
• FIERY
• MILE
• GAIA-1
• 复杂环境下安全导
航仍然具有挑战
• 有效地预测可能地
将来
• GAIA-1
• Video,text,action
• 真实地驾驶场景数据
• 可以用文本、动作细粒度地控制生
成
• 生成samplse,加
速训练

背景02.1

背景
自动驾驶之心
预测将来的
重性
Worldmodel
的方法尝试
现有方法问题:
• Labeled data 很难大量获取
• 仿真器上的数据不能全面代表真实世界的复杂性
• 很难产生复杂多样、且真实的将来事件的样本

背景
自动驾驶之心
图像、视频生成
• 图像、视频生成最近很热门
• 但是更专注于生成的内容的真实性
• 生成具体事件的数据比较困难
• 这需要结合world的演化
• 精确的预测将来
• 鲁棒的决策

背景
自动驾驶之心
提出新的方案: GAIA-1
• 结合worldmodel 和视频生成各自的优势
• 分成两部分
• Scene high-level的信息建模 (world model)
• Video diffusion decoder 出高质量的数据

背景
自动驾驶之心
方法核心理念
• Worldmodel 用的是图像的VQ方式进行离散化
• 将预测将来转化为预测下一个token.
• 通过自回归的方式在latent space中产生将来的latent表示.
• Video diffusion decoder
• 基于大量丰富的训练数据产生smooth, 真实的视频

背景
自动驾驶之心
GAIA-1的能力及
优点
• 多模态的: video、text、action
• 自监督 & Scale
• 明白并能够区分真实世界中的信息:
• 车辆,行人,道路....
• 基于自车action,细粒度地控制生成的未来
• 可以接收自车action及文本作为condition
• 明白3D几何信息:
•  比如由于道路不平导致的变化
• 能泛化生成训练数据之外的case
• 生成开出道路边界的异常数据

效果03

效果
自动驾驶之心
能够理解 世界 的生成规则

效果
自动驾驶之心
能够生成多种可能的未来

效果
自动驾驶之心
控制模型生成特定的驾驶场景

效果
自动驾驶之心
生成从未见过的驾驶场景

效果
自动驾驶之心
与其他交通参与者的交互

效果
自动驾驶之心
基于自车action的控制生成

效果
自动驾驶之心
它车对自车行为的反应

效果
自动驾驶之心
基于文本的生成

效果
自动驾驶之心
基于文本&action 生成

效果
自动驾驶之心
长时间生成

方法&实验04

方法
自动驾驶之心
Model Architecture
• Token化
• world model
• Video decoder

方法
自动驾驶之心
leverage three different input modalities (video, text, action), which are encoded into a shared d-
dimensional space.
Encoding image、text、action
• 比如 输入图像是 288x512时, D取16则
n=288/16x512/16 = 18x32 = 576

方法
自动驾驶之心
Image Tokenizer
• Vocabulary
size的大小
如何选择?
• 如何token
化?
两个目标:
1. 压缩信息,方便
处理
2. Token具有语义,
有利于训练

方法
自动驾驶之心
Image Tokenizer
• [28]: codebook
• [29]: Dino蒸馏
• [34]: l2 normalization
• [32]: perceptual loss
• [33]: GAN loss
• [28]: commitment loss
两个目标:
1. 压缩信息,方便
处理
2. Token具有语义,
有利于训练

方法
自动驾驶之心
[28] VQVAE:Neural Discrete Representation Learning
• 有利于codebook的学习

方法
自动驾驶之心
[29] BEIT V2: Masked Image Modeling with Vector-Quantized Visual Tokenizers
• 这里的l2-norm 出自于[34] ViT-vqgan 主要是提升codebook的利用率

方法
自动驾驶之心
DINO蒸馏后效果对比
DINO蒸馏后: 更具语义.

方法
自动驾驶之心
[33] Taming Transformers for High-Resolution Image Synthesis
• Perceptual loss & GAN loss
• Perceptual loss 出自 2016. Li Fei-Fei: Perceptual Losses for Real-Time Style Transfer and Super-Resolution

方法
自动驾驶之心
Text & Action
注意这里有两个position embedding:
• Temporal embedding
• Spatial embedding

方法
自动驾驶之心
World Model

方法
自动驾驶之心
Video Decoder
• 3D Unet
• 训练时的输入是 image tokenizer得到的token.
• 推理时的输入是worldmodel 生成的将来的token.
• 基于image & video 生成的任务来联合训练这个模型
• 单桢的任务利于 生成质量高的图片
• 时序的任务利于保持桢间一致性
• image generation, video generation, autoregressive
decoding, and video interpolation.

实验04

实验
自动驾驶之心
1. Dataset
• 4700个小时的驾驶数据. 如果一个人每天开8个小时的车的话,相当于 588天.
• 25HZ, 约4.2亿 的图片数据
• 各个数据点的权重与给
定特征的经验分布成反
比.
• 平衡地理和天气条件,
确保我们的tokenizer能
够充分表示各种场景。
• 对于worldmodel与video
decoder:
• 天气,经纬度,
转向行为、速度
• 验证集(400小时)
• 未开过的道路区
域,
• 开过的道路区域

实验
自动驾驶之心
2.Training
Tokenizer的训练
World Model的训练

实验
自动驾驶之心
2.Training
VideoDecoder的训练

性能
自动驾驶之心
Capabilities and Emerging Properties
• 学习高级结构和场景动态:
• 生成连贯的场景,其中object 在合理的位置上并有交互
• 表明模型不仅仅是记住统计数据模式,而是理解了环境世界的基本规则.

性能
自动驾驶之心
Capabilities and Emerging Properties
• 泛化性和创造力:
• 可以生成超出训练集外特定实例的新颖且多样化的视频。
• 可以产生训练数据中未明确存在的对象、运动和场景的独特组合,展现
出卓越的泛化能力。
• 表明对视频序列的潜在生成规则的理解
和其他交通参与
者的交互
自车行为的多种
情况

性能
自动驾驶之心
Capabilities and Emerging Properties
• 泛化性和创造力:
• 可以生成超出训练集外特定实例的新颖且多样化的视频。
• 可以产生训练数据中未明确存在的对象、运动和场景的独特组合,展现
出卓越的泛化能力。
• 表明对视频序列的潜在生成规则的理解
不同密度的交通
场景

性能
自动驾驶之心
Capabilities and Emerging Properties
• 情境意识:
• GAIA-1 可以捕获情境信息并生成体现这种理解的视频。
• 例如,它可以根据初始条件或提供的上下文在视频中生成连贯的动
作和响应。
• GAIA-1 展示了对 3D 几何的理解,有效捕捉由道路不平整(例如减速带)。
• 表明模型主动处理和总结给定信息以生成适当的视频序列
基于文本实现
对场景的控制
生成

性能
自动驾驶之心
Capabilities and Emerging Properties
基于自车动作
实现对场景的
控制生成

回顾、总结、思考05

总结
自动驾驶之心
•  GAIA-1 是自动驾驶的生成世界模型。
• 世界模型将未来预测任务转变为下一个token预测
任务。
• GAIA-1 通过自监督全面了解环境、能够区分汽车、卡车、
bus、行人、骑自行车者、道路布局、建筑物和交通信号
灯等各种概念的能力。
• GAIA-1 利用video diffusion model的功能来生成真实的驾
驶场景,从而可以作为模拟器使用,以及生成对抗性数据
•  GAIA-1 是一种多模态的方法,可以通过文本和基于动作
的token的组合来控制自车辆的动作和其他场景属性
• GAIA-1 展示了世界模型能够理解、预测、适合现实世界
的复杂性。
• 局限:
• 自回归生成过程虽然非常有效,但运行速度慢.
• 生成视频一致性还是有待提高(我们观察发现的)
• 思考:
• 如何生成视频的同时出自车接下来控制信号/轨迹?
• 如何生成环视视频?  对一致性要求更高.

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
获取更多硬核干货
公众号
知识星球
自动驾驶与
AI
全栈技术学习
+
领域大咖交流
+
职位内推! 46

<!-- course-full-migration:autodrive:世界模型与自动驾驶论文带读课程-2f33d900 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20240115-世界模型与自动驾驶论文带读课程（视频+答疑） · 第六讲

主  讲:树森
公众号:自动驾驶之心
World Models 第六讲
DriveDreamer: Towards Real-world-driven World Models for Autonomous Driving

自动驾驶之心
全栈知识矩阵
自动驾驶之心,专注自动驾驶与
AI
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量
图文教程和
P
aper
分享
视频号
技术视频一站式分享

目录
1
2
3
4
题目&摘要解读
背景
实验
5 回顾、总结、思考
方法

01 题目 & 摘要

题目&摘要
自动驾驶之心
• 世界模型
• 尤其是自动驾驶领域的世界模型,由于其理解驾
驶环境的能力受到广泛关注。
• 在生成高质量驾驶视频和安全的驾驶policy方面
具有巨大的潜力。
• 之前研究局限
• 主要关注游戏环境或模拟器
• 缺乏对现实世界驾驶场景的表征
• DriveDreamer 是第一个根据现实驾驶场景建立的世界模型
• 在 nuScenes 上实现的 DriveDreamer,
• 能够生成精确、可控的视频
• 捕捉现实世界交通场景的结构约束
• 能够生成合理的驾驶策略
• 提出DriveDreamer
• 完全基于现实世界驾驶场景的世界模型
• 鉴于在复杂的驾驶场景中对世界进行建模需要巨
大的搜索空间,用扩散模型来构建复杂环境
• 引入了两阶段训练pipline
• 在初始阶段,DriveDreamer 深入了解结
构化交通约束,
• 而后续阶段则使其具备预测未来状态的
能力。
Motivation
方法
效果

背景02

背景
自动驾驶之心
AGI & 自动驾驶
Worldmodel 方法
• 世界模型有望生成多样化
且真实的驾驶视频,甚至
涵盖长尾场景,可用于训
练各种驾驶感知方法。
• 世界模型中的预测能力促
进了端到端驾驶,开创了自
动驾驶的新纪元.

背景
自动驾驶之心
World model 的做法
• 从观察到的视觉序列推
断推断环境的未来状态
• 有效地模拟场景中的对
象和实体如何随时间演
变
历史研究进展
• ISO-Dream 明确地将视
觉动态信息分解为可控
和不可控状态
• SEM2 [13]将Dreamer框
架扩展到BEV分割图,
利用强化学习(RL)进
行训练。
• MILE [29]通过模仿学习,
将世界建模纳入BEV
semantic空间,
局限

背景
自动驾驶之心
提出DriveDreamer
• 提出了 DriveDreamer,它开创了根据真实驾驶视频
和人类驾驶员行为构建综合世界模型的先河。
• 引入了自动驾驶扩散模型(AutoDM),该模型能
够创建复杂驾驶环境的全面表示
方法上分两个训练阶段:
• 在第一阶段,将结构信息作为条件来训练Auto-DM,
这显着提高了采样效率。因此,Auto-DM 在理解
现实世界驾驶场景方面表现出卓越的能力,特别
是在动态前景物体和静态背景方面。
• 在第二阶段,通过视频预测建立世界模型, 这使得
DriveDreamer能够根据不同的驾驶策略预测驾驶环
境的变化
此外,DriveDreamer 还扩展了其预测能力,可以根据
历史观察和 Auto-DM 特征来预测驾驶policy,
从而创建一个可执行的、可预测的世界模型

方法03

方法
自动驾驶之心
整体流程
两阶段训练流程

方法
自动驾驶之心
First-stage Training

方法
自动驾驶之心
First-stage Training
Step1 training:  learning the traffic structural constraints
• 输入: single frame of structured traffic conditions
• 监督:   a single-frame image
Structured traffic conditions: (人工得到或用模型)
• HDMaps: HxWx3
• lane boundary
• lane divider
• Pedestrian crossing
• 3D boxes:  Num x 16
• eight-corner 3D boxes are projected onto the
image plane
• Box classes: Num

方法
自动驾驶之心
First-stage Training
Step2 training:  gain a deeper understanding of the intricate motion transitions in driving scenarios
• 输入:multiple frames of structured traffic conditions
• 监督:   driving videos
Structured traffic conditions: (人工得到或用模型)
• HDMaps: NxHxWx3
• lane boundary
• lane divider
• Pedestrian crossing
• 3D boxes:  NxNum x 16
• eight-corner 3D boxes are projected onto the
image plane
• Box classes: NxNum
• Temporal attention layers:
• focus on the temporal dynamics
• capture and interpret the nuanced temporal aspects of driving scenes

方法
自动驾驶之心
First-stage Training: 不同conditions的处理方式
HDMaps: NxHxWx3
• encoded by convolution layers and then
concatenated with Zt
3D-boxes: NxNumx16
• Ce: embed box categories features
• Fourier(B): Fourier embedding
• v: Unet features
• \eta 可学习的参数
• TS: token selection
• Tpos: temporal position embeddings

方法
自动驾驶之心
First-stage Training
Gated Self-Attention

方法
自动驾驶之心
Second-stage Training predict the future and interact with the environment

方法
自动驾驶之心
Second-stage Training predict the future and interact with the environment
where μ θ , σ θare layers to learn Gaussian parameters.
Action prediction
DriveDreamer has acquired a comprehensive understanding of the
driving world, encompassing the structural constraints of traffic,
predictions of future driving states, and interaction with the
established world model.

方法
自动驾驶之心
MILE VS DriveDreamer
并没有先验与后验的KL-loss项
• MILE 更侧重于预测action (基于将来的场景得到合理的驾驶policy)
• DriveDreamer 侧重于生成视频 (基于已有的action 得到场景)

实验04

实验
自动驾驶之心
Dataset
• Nuscenes
• Video 12HZ
• 3d-box: 2HZ
Object interpolation
Driving action inputs:
• The yaw angle
• The velocity
Text conditions
• Weather
• time
Auto-DM
• Based stable diffusion v1.4.  frozen
• Frame 大小 448x256
• Second training:
• predict 16 driving videos  I[1:16]
• Predict 16 future driving actions   A[17:32]

实验
自动驾驶之心
对照整体结构图理解输入与输出

实验
自动驾驶之心
Evaluation
• 生成质量指标
• FID  & FVD
https://github.com/mseitzer/pytorch-fid
• verify the generated images enhance
the training of driving perception
methods
• Baseline Methods
• FCOS3D
• BEVFusion
• Driving policy generation  [STP3]
• Trajectories for future 3 seconds

实验
自动驾驶之心
Controllable Driving Video Generation
1. DriveDreamer可以在结构化交
通条件下生成多样化的驾驶视
频
2. 生成的图像可以增强驾驶感知
方法的训练
3. DriveDreamer 通过响应不同的
输入动作控制车辆的轨迹,从
而生成多样化的驾驶视频
生成质量比较提升感知性能

自动驾驶之心
DriveGAN
Pretraining stage
Dynamics Engine

自动驾驶之心
STP3: End-to-end Vision-based Autonomous Driving via Spatial-Temporal Feature Learning

实验
自动驾驶之心
Driving Action Generation
AD-MLP
UniAD
VAD

回顾、总结、思考05

总结
自动驾驶之心
• DriveDreamer 代表了世界模型领域的重大进步,特别是
在自动驾驶领域。通过关注现实世界的驾驶场景并利用
扩散模型的能力
• DriveDreamer 展示了其理解复杂环境、生成高质量驾驶
视频的能力。
• 虽然之前的研究主要集中在游戏或模拟环境上,但
DriveDreamer 扩展了世界模型的边界
• DriveDreamer 为自动驾驶的未来研究提供了新的思考方
向,强调了真实世界的表示对于更准确的建模和决策的
重要性。
思考:
1. 生成环视的效果与方法需要验证
• Frame-wise attention 如何保证几何一致性?
2. 生成的视频里面是否可以有标注信息
3. 长时间的生成

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
获取更多硬核干货
公众号
知识星球
自动驾驶与
AI
全栈技术学习
+
领域大咖交流
+
职位内推! 30

<!-- course-full-migration:autodrive:世界模型与自动驾驶论文带读课程-6e0f3768 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20240115-世界模型与自动驾驶论文带读课程（视频+答疑） · 第八讲

主  讲:树森
公众号:自动驾驶之心
World Models 第八讲
ADriver-I: A General World Model for Autonomous Driving

自动驾驶之心
全栈知识矩阵
自动驾驶之心,专注自动驾驶与
AI
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量
图文教程和
P
aper
分享
视频号
技术视频一站式分享

目录
1
2
3
4
题目&摘要解读
背景&相关工作
实验
5 回顾、总结、思考
方法

01 题目 & 摘要

题目&摘要
自动驾驶之心
Motivation
方法
优点
- MLLM & Diffusion
- 提供一种新思路
- 提出Adrivier-I
- 以vision-action
pairs作为输入
- 自回归地预测
控制信号
- 然后再用预测
的控制信号作
为condition 预
测将来的桢。
- ......
- Adriver-I achieves
the autonomous
driving in the world
created by itself.
- 在nuScenes和私有
数据集上表现很好

背景 & 相关工作02

背景
自动驾驶之心
自动驾驶的发展
两点观察
• 传统的分模块化的方式可解释性较强:
• 感知
• 预测
• 规划
• 控制
• 人类驾驶员通过视觉信息以端到端的方
式调整方向和油门(刹车)
• 人类驾驶员能够预测 near feature
• 思考: 能否像人类驾驶员一样直接输出控
制信号并且预测将来的场景.
方法
1. 利用MLLM & LLM的推理能力和泛化能力
2. 受MLLM中interleaved document 影响 , 提出the interleaved
vision-action pair:  统一视觉features和控制信号的格式.
3. 将控制信号用文本来表达
4. 把历史 vision-action pairs 和当前的视觉tokens 作为输入, 预测
当前桢的 控制信号
5. 再基于历史的 vision-action pairs 和预测的控制信号 用VDM 预
测接下来的frames. 【意味着预测的action会直接影响将来的
场景生成】

相关工作
自动驾驶之心
Multimodal Large Language Models
• LLaMA
• LLaVA
• BLIP-2
• ......
End-to-end Autonomous Driving
• ST-P3
• UniAD
• VAD
• ......
Generative Models for Autonomous Driving
• VQVAE
• VQGAN
• BEVGen
• BEVControl
• Panacea
World Models for Autonomous Driving
• GAIA-1
• DriveDreamer

相关工作
自动驾驶之心
GAIA-1
GAIA-1能够生成驾驶场景,但是不能够预测
控制信号;
DriveDreamer 能够生成驾驶场景, 同时预测
action, 但是需要一些先验信息.(HDMap, 3d-
bboxes.)

相关工作
自动驾驶之心
RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control

方法03

方法
自动驾驶之心
Overall Pipeline

方法
自动驾驶之心
Multi-modal Large Language Model  & VDM
• A pretrained LLM: Vicuna-7B-1.5
• A visual encoder: CLIP-ViT-Large
• A visual adapter: Two multi-layer perceptron (MLP) layers
• pretrained by LLaVA-7B1.5
VDM: video diffusion Model
• Based Stable-diffusion 2.1
• enhanced with temporal-awareness
modules: 一致性
• Historical frames & control signals

方法
自动驾驶之心
Prompt Construction
• 可以做多轮的对话,以适合不同
长度的frames.
• 把未来的生成和action的预测都
统一在 word embedding space中.
对话结构
SYS: system prompt
STOP: stop token.

方法
自动驾驶之心
Prompt Construction
• VDM 的text-encoder没有LLM 那么强大的推理能力。
• 当转向角值小于0时,很难理解车辆的右转
• 当值大于0时,很难理解车辆的左转
• 为了解决这个问题,使用GPT3.5 把low-level的控制信号转化
为运动描述

实验04

实验
自动驾驶之心
Dataset
• Nuscenes
• Private dataset
评价标准

实验
自动驾驶之心
私有集上好的原因:
1. 场景简单,多为高速, speed与steer 变化
不大
2. 私有集数据量大(1.4M > 23K)

实验
自动驾驶之心

实验
自动驾驶之心
直接预测速度或转向角的绝对数字会产生更好的性能
实验选择的是3位小数
Multi Round监督会更好

实验
自动驾驶之心
生成效果展示
生成质量评估

实验
自动驾驶之心

回顾、总结、思考05

总结
自动驾驶之心
思考:
1. VDM可能会生成一些质量差的图片,这对接下来的
action的预测会有影响
2. 性能远远达不到上车的要求
3. MLLM与VDM是分开训练的, 无法享受端到端训练
的好处
4. 没有导航信息的输入,会影响长距离,长时间的生
成
• 在本文中,我们构建了一个名为 ADriver-I 的自动驾驶世界模型。它将MLLM与VDM以合理的方
式集成在一起。它可以直接基于当前帧和历史visual-action pairs 输出action.

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
获取更多硬核干货
公众号
知识星球
自动驾驶与
AI
全栈技术学习
+
领域大咖交流
+
职位内推! 25

<!-- course-full-migration:autodrive:世界模型与自动驾驶论文带读课程-39b9ec65 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20240115-世界模型与自动驾驶论文带读课程（视频+答疑） · 第九讲

主  讲:树森
公众号:自动驾驶之心
World Models 第九讲
Driving into the Future: Multiview Visual Forecasting and Planning with World Model for Autonomous Driving

自动驾驶之心
全栈知识矩阵
自动驾驶之心,专注自动驾驶与
AI
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量
图文教程和
P
aper
分享
视频号
技术视频一站式分享

目录
1
2
3
4
题目&摘要解读
背景&相关工作
实验
5 回顾、总结、思考
方法

01 题目 & 摘要

题目&摘要
自动驾驶之心
Motivation
Methods &
Results
提前预测未来事件
并评估可预见的风
险

背景 & 相关工作02

背景
自动驾驶之心
端到端自动驾驶最
近引起了广泛的关
注
疑问
示例
纯粹根据人驾数据轨迹进行训练的
端到端planner对于OOD的case是否
具有足够的泛化能力?
新的思路
• 开发一种预测模型来提高自动驾驶
的安全性,
• 该模型具有预见的能力(知道怎么
开是安全的,怎么开不是安全的)
• 这个模型被称为world model:
• 根据当前状态和自车行为
预测未来的状态.
• 能预测未来的好处是,在
做决策之前,获取到不同
可能性未来的反馈,以便
于更好地进行规划.

背景
自动驾驶之心
World model 的进展与挑战
- Dreamer & DreamerV2 等world model 的方法在游
戏以及实验室机器人环境下表现出不错的效果;
- 但是要实现端到端的自动驾驶的world model 还有
一些挑战:
- 自动驾驶的world model 需要在高分辨率像素空间中建模
- 低分辩率图像或是矢量空间无法有效地表现现实世界中大量细粒度
的元素或者信息,或者事件
- 向量空间的模型需要额外的向量标注,并且受感知模型的效果影响
- 生成多个视角下(环视)一致的视频很困难,之前的工作都是基于前视相机
来做的. (思考为什么要环视?)
- 需要适配各种模态的条件(不断变化的天气,光照条件,自车action, 道路,
其他交通参与者的行为....)

背景
自动驾驶之心
提出Drive-WM:
• Based on Video diffusion model
• 引入了多视图建模、时序建模
• 为了提高不同view间的一致性,对联合建模进行了
分解
• 针对不同模态的信息,设计了一个统一的接口
• 在能够生成环视视频的基础之上, 探索出了端到端
planning方法,来提高驾驶的安全性.
贡献:
1.提出了Drive-WM,一种多视角的世界模型,能够在自动驾驶场景中生
成高质量、可控且一致的多视角视频
2.在nuScenes数据集上的大量实验展示了生成的视频的质量和可控性都
非常的好, Drive-WM 还实现了卓越的多视图一致性效果
3.该方法率先探索世界模型在自动驾驶端到端planning中的潜在应用。
通过实验证明,该方法可以提高planning的整体合理性和OOD下的鲁棒性。

相关工作
自动驾驶之心
• VQVAE
• VQGAN
• DriveGAN
• GAIA-1
• DriveDreamer
World Models for Planning
• Dreamer
• DreamerV2
• MILE
Video Generation and Prediction

方法03

方法
自动驾驶之心
Planning by world model

方法
自动驾驶之心
Overview of the method

方法
自动驾驶之心
Multi-view Video Generation
Joint Modeling of Multiview Video
Temporal
attention
Viiew
attention
Tuning

方法
自动驾驶之心
Multi-view Video Generation
Factorization of Joint Multiview Modeling

方法
自动驾驶之心
Multi-view Video Generation
Unified Conditional Generation
输入的信息有:
• Context frames
• Text descriptions
• Ego actions
• 3D boxes
• BEV maps
• Reference views

方法
自动驾驶之心
World Model for End-to-End Planning
Tree-based Rollout with Actions
Image-based Reward Function
基于生成的视频做感知
Object reward:
• 和其他交通参与者的距
离(避免发生碰撞)
Map reward:
• 使自车保持在可行
驶区域内,以及与
道路的中心线保持
一致
Rewards from non-vectorized representation
• GPT-4V

方法
自动驾驶之心
World Model for End-to-End Planning

实验04

实验
自动驾驶之心
Dataset
• Nuscenes
1600x900 –> 1600x800
-> 384x192
Quality evaluation.
• FID & FVD.
Multiview consistency evaluation
• KPM (Key Points Matching) score
• pre-trained matching model 计算生
成的图像和真实的图像之间的
matched key points的pairs的数量
Controllability evaluation
• Using pre-trained perception models
• Fg/bg segmentation
• 3D object detection
• Online map construction
Planning evaluation
• Open-loop evaluation metrics for end-to-
end planning
• L2-error & collision rate
Factorization 训练时, 可以随机选取一
个view作为 stitched view.
Factorization 推理时,
• 先定义好 reference views, 对应的
reference views的videos会先用joint
model 产生, 然后再基于生成的
reference videos及历史的context
frames 生成 stitched views的视频.

实验
自动驾驶之心
生成质量对比
• 对于multi-view image generation 去掉了 temporal layers, 达到了12.99的FID.
• 对于 video generation 达到了15.8的FID和122.7的FVD.
• The first work to generate consistent multi-view videos

实验
自动驾驶之心
Controllability
• 对于前景的可控性, 用的是3D目标检测的mAP指标 还有分割的mIoU指标.
• 对于HDMap 也用的是 mAP指标
• 说明了 unified condition interface的有效性
• 展示了world model 作为 neural simulator的潜力

实验
自动驾驶之心
Ablation Study for multiview Video Generation
Unified condition
• Layout 对于模型的能力
有很大影响
• 时序信息对于视频生成
质量也很有帮助
Model design
• Temp layers & view
layers都对一致性的提
升有微弱的影响.
Factorized multiview generation
• KPM from 45.8% to 94.4%; 充分说明
factorized的有效性

实验
自动驾驶之心

实验
自动驾驶之心
Exploring Planning with World Model
• 验证生成的futures对于planning是有帮助的;
• 对于提升OOD cases的效果至关重要
• Tree-based planner 超
过了随机的
commands, 并且接近
于GT的commands的
效果
• 两种reward方法各自的
有效性
• 一起使用效果最好

实验
自动驾驶之心
Exploring Planning with World Model
Recovery from OOD ego deviation.
• 第二行说明加了OOD
的数据后,效果明显
下降
• 第三行说明将World
Model生成的数据加
入训练后对于OOD的
case 效果明显改善

实验
自动驾驶之心
Exploring Planning with World Model
Counterfactual Events
• 给定初始的观测和action, Drive-WM能够产生一些反事实的events.
• 产生这样的数据可以提升训练集的丰富程度,对于解决corner cases很有帮助.

回顾、总结、思考05

总结
自动驾驶之心
• 提出 Drive-WM,第一个自动驾驶多视图世界模型。
• 该方法展示了在不同条件下生成高质量且一致的多视图视频的能力,
• 可以利用文本描述、
• Layout
• 自车动作
• 引入的分解视图的方法显着增强了各视图之间的一致性。
• 在nuScenes 数据集上的大量实验表明,该方法可以增强planning的整体合理性和OOD情况下的
鲁棒性。
思考:
• 个人认为分解视图的方法不够本质. 如果想
从根本上解决一致性,应该引入3D信息.
• 生成OOD的cases这个应用思路很好.

其他结果
自动驾驶之心
基于不同的自车action, 生成不同的futures.

其他结果
自动驾驶之心
正常场景生成

其他结果
自动驾驶之心
罕见场景生成

其他结果
自动驾驶之心
天气、光照条件的改变 (保持相同道路结构和障碍物不变, 相当于丰富了训练集)

其他结果
自动驾驶之心
基于自车action 控制futures的生成
方向盘
速度大小

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
获取更多硬核干货
公众号
知识星球
自动驾驶与
AI
全栈技术学习
+
领域大咖交流
+
职位内推! 35

<!-- course-full-migration:autodrive:世界模型与自动驾驶论文带读课程-b2f0ce6f -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20240115-世界模型与自动驾驶论文带读课程（视频+答疑） · 第十讲

主  讲:树森
公众号:自动驾驶之心
World Models 第十讲
MUVO: A Multimodal Generative World Model for Autonomous Driving with Geometric Representations

自动驾驶之心
全栈知识矩阵
自动驾驶之心,专注自动驾驶与
AI
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量
图文教程和
P
aper
分享
视频号
技术视频一站式分享

目录
1
2
3
4
题目&摘要解读
背景&相关工作
实验
5 回顾、总结、思考
方法

01 题目 & 摘要

题目&摘要
自动驾驶之心
Motivation
Methods
• 学习自动驾驶中的无监督世界
模型有潜力提升系统的推理能
力
• 之前的工作忽略了世界的物理
属性,仅关注传感器数据
• 提出MUVO
• 一种具有几何Voxel表示的多模
态世界模型
• 利用相机和lidar的数据学习与传
感器无关的世界几何表示
• 该表示可以直接供下游任务
(planning)使用, 并且该表示提
升了图片和lidar的预测质量.
• 能够做到多模态的未来预测

背景 & 相关工作02

背景
自动驾驶之心
对于自动驾驶汽车来说,
理解场景并预测多个可能
的未来至关重要
• 为了实现这一目标,最近出现了以动作为条件的生成式世界模型,它学习世
界的latent表示并预测未来状态 。
• 然而,大多数现有的世界模型都采用 RGB 图像作为输入,并在简单的环境中
运行,使得它们无法胜任自动驾驶这项复杂的任务。
提出新思路
• 利用自动驾驶车队收集的大量未标记传感器数据.
• 采用原始的高分辨率相机图像和激光雷达点云作为输入来
学习世界模型,并预测以行动为条件的多模态未来观测。
• 为了让模型对环境有深刻的理解,模型还学习了与传感器
无关的 3D 世界几何表示
• 提出一种新颖的无监督生成式世界模型, 利用
自动驾驶车辆的多模态传感器设置并预测相机
和激光雷达的未来观测。
• 一种新颖的方法来学习与传感器无关的、可操
作的,以 3D 几何体素占用来表示的世界模型
• 一种以动作为条件的 3D 占用预测的新颖方法,
扩展了最先进的技术
贡献

相关工作
自动驾驶之心
World Models
• Dreamer
• DreamerV2
• MILE
• SEM2
• DriveDreamer
• GAIA-1
依赖label,
privileged 信息, 专
家设计的状态空间

相关工作
自动驾驶之心
Sensor Fusion
• 自动驾驶中的融合方法通常使用camera
和lidar做融合的比较多。
• 有很多工作是在 BEV上对camera-lidar
做融合。
场景补全
• MonoScene 是第一个从单个 2D 相机
图像推断 3D 语义体素的工作,重建可
见区域并推断被遮挡的区域;
• OccDepth 使用摄像机来获取深度
Lidar 感知
• VoxelNet
• Voxel R-CNN
• PV-RCNN++

方法03

方法
自动驾驶之心
Overview
• 首先使用基于 Transformer 的架构处理、编码和融合高分辨率 RGB 相机数据
和激光雷达点云。
• 其次,将传感器数据的latent 表示提供给转换模型,以导出当前状态的概率
模型,然后进行采样,同时预测未来状态的概率模型并从中采样。
• 最后,从概率模型中解码未来的状态,预测未来的RGB 图像、点云和 3D 占用
作者认为之前的世
界模型主要学习数
据中的模式,而不
是对现实世界进行
建模。
而该方法学习与传
感器无关的几何占
用表示,提供了对
物理世界的基本理
解。

方法
自动驾驶之心
Observation Encoder
之前的多模态世界模型 [90, 112] 基于低分辨率输入,无法捕获驾驶场景中的相关
细节 [15, 40]。而我们的模型建立在自动驾驶汽车的典型传感器设置之上,包括
相机和激光雷达。

方法
自动驾驶之心
Multi-Modal Fusion
• 把camera features与lidar features 进行
reshape
• The learnable sensor embeddings 用来
代表sensor category.
• 最终transformer输入的每个token为
• 不同传感器的tokens concat 起来,送入
transformer
• 再reshape回原来的维度
• Pooling 成 1D features.
• 再结合 route maps, speed
features.
• 再过MLP得到新的1D features,
送入Transition model.

方法
自动驾驶之心
Transition Model
• 采用MILE的架构

方法
自动驾驶之心
Multi-Modal Decoder
• 之前的世界模型解码为抽象表示、camera 或 lidar 数据。
• 该方法解码为
• 高分辨率camera数据
• 激光雷达数据
• 与传感器无关的 3D 占用表示,代表物理世界的几何属性
• 解码器的输入是潜在动态状态 (st, ht)
2D Decoder
• 对于camera和lidar的range view进行解码时
用的是相同的结构. (range view 是无损的,可
以直接转成3D)
• 直接从输入的Dtx1x1经过不同大小的kernel
得到camera和lidar的CxHxW大小的输出.
3D Decoder
• 基于动作预测3D占据,利用对物理世界的更好理解
• Learnable tensor T0(CxXxYxZ)
• C: channel
• XxYxZ tensor size (grid size)
除了传感器数据之外,还解码为3D几何占用体素。

方法
自动驾驶之心
Multi-Modal Decoder

方法
自动驾驶之心
Training Losses
MonoScene中的SCAL

实验04

实验
自动驾驶之心
• 使用专家强化学习agent在 CARLA 模拟环境中
收集了训练数据集。
• 数据收集涵盖四个城镇(Town01、Town03、
Town04、Town06)和四种天气条件(晴朗中
午、潮湿中午、暴雨中午、晴朗日落),以
10 FPS 的频率收集。
• 对于每个城镇,执行了 25 次运行,每次持续
300 秒,随机选择天气条件,总计 8.3 小时或
300,000 帧数据。
• 对于每一帧,保存RBG图像、深度图、点云、
route map、速度 v ,动作 a (加速度\转向角)
为了验证我们的模型,采用与之前相同的设置,但创建了两个不同的验证集。对
于每个城镇,我们使用以下设置执行五个 300 秒长的驾驶任务:
• 验证集1:
• 该集使用与训练集相同的城市和天气条件。
• 驾驶路线是随机的,从而确保与训练数据中的路线不同。
• 主要目标是评估我们的模型在熟悉的环境中学习的有效性。
• 验证集2:
• 我们保持与训练集中相同的城市,但引入不同的天气条件(软雨日
落、湿日落、多云中午、中雨日落)。
• 驾驶路线是随机的,确保它们与训练集中的路线不同。
• 旨在评估模型在面临domain shift时的性能,评估其泛化能力和鲁棒
性。
验证集训练集
Training 细节
• 以0.2s为间隔从数据集中进行采样, T=12桢.(在体素重建时用的是T=6)
• Batchsize=16
• 验证过程中,用历史的4桢作为观测,预测接下来2桢的结果

实验
自动驾驶之心
Sensor Fusion
Encoders and Fusion Methods
Image Prediction
• RV-RN-TR效果比较好
• 而bev并未显示出优势
Point Cloud Prediction
• 基于range view的方式要比
PointPillars要有优势
• 基于Transformer的融合方式也
要好于其他方式

实验
自动驾驶之心
3D Occupancy Prediction
对于 3D 占用表示,感兴趣的是占用模型是否可以仅从相机和
激光雷达数据的预训练模型中受益,因为它的计算效率更高,
Impact on 3D Occupancy Predictions
• Pre-Trained-Frozen(PTF):采用预训练模型,但冻
结所有权重,仅训练体素解码器
• 评估仅微调模型的体素解码器的影响,
同时保持网络的其余部分不变,用来评
估有关物理世界的几何信息是否已被学
到.
• Pre-Trained-Open(PTO): 预训练的权重作为初始
化,整个网络在训练期间进行权重更新。
• 分析预训练的权重如何影响学习过程
• No Pre-Training(NPT): 从头开始训练网络,不使
用任何预训练的权重
• 确定预训练权重是否有助于更好的 3D
占用预测
• NPT的4个指标在两个验证集上的效果差不多
• PTF和PTO在验证集1上的效果更好(不包括第二个指标)
• 对于IOU-, 发现在验证集2上效果更好

回顾、总结、思考05

总结
自动驾驶之心
• 提出了 MUVO,一种无监督的生成世界模型,
• 具有 3D 占用体素形式的几何表示。
• 利用自动驾驶车辆的典型多模态传感器设置,处理原始的高维相机和激光雷达数据。
• 模型能够预测和解码多样化且合理的高分辨率未来观测结果。
• MUVO 利用现实世界的几何知识,学习与传感器无关的 3D 占用表示。
• 预测的 3D 占用网格可以直接用于下游任务,例如规划
• 模型仍然存在一系列失败案例,这在一定程度上可归因于模拟环境。在未来的工作中,利用研
究车辆收集的真实世界数据来扩大无监督方法,利用更大、更多样化的驾驶数据。
思考:
• 整体结构和MILE很相似, 但是采用了lidar,而且针对lidar,
用了range-view的方式.

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
获取更多硬核干货
公众号
知识星球
自动驾驶与
AI
全栈技术学习
+
领域大咖交流
+
职位内推! 24

## 推荐学习资源

- [World Models (arXiv:1803.10122)](https://arxiv.org/abs/1803.10122)
- [NVIDIA Cosmos (arXiv:2402.17177)](https://arxiv.org/abs/2402.17177)
- [Genie: Generative Interactive Environments (arXiv:2402.15319)](https://arxiv.org/abs/2402.15319)
- [Model-Based Reinforcement Learning 综述](https://arxiv.org/abs/1809.01515)

## 关联技能点

→ `wfm`、`cosmos`、`video-tokenizer`、`diffusion`、`planning`、`model-rl`

<!-- merge:world-model -->

## 并入：长时程世界状态保持

### 技能概述

长时程世界状态保持关注模型在“看不见之后”是否仍知道世界发生了什么。物体被遮挡后仍存在、杯子被推倒后水会继续流、打开的门不会自动关上——这些都需要状态记忆和因果推演，而不是逐帧独立生成。它是交互式世界仿真、机器人规划和视频理解的核心能力。

主线是：**状态表示 → 物体恒存 → 延迟效应 → 因果归因 → 状态更新与回滚**。

```mermaid
flowchart TD
    O[观测] --> E[物体/关系状态提取]
    E --> M[持久世界状态]
    A[动作] --> M
    M --> P[下一状态预测]
    P --> D[延迟效应队列]
    D --> M
    M --> V[可查询状态]
```

### 关键要点

- **物体恒存性**：物体离开视野后仍应保留位置、属性和存在概率，而非“看不到就不存在”。
- **状态持久**：门、抽屉、灯光、温度等状态会在时间上延续，直到有事件改变它。
- **延迟物理效应**：推动、倾倒、滚动、扩散等后果可能在数秒后才显现，需要短期动力学记忆。
- **因果后果建模**：区分“先后出现”和“由动作导致”，避免把相关当因果。
- **可回滚状态**：策略 rollout 或反事实推演需要保存/恢复状态快照。
- **不确定性管理**：遮挡和传感器缺失使状态估计概率化，不能过度确信。

### 状态表示

| 表示 | 内容 | 优点 | 局限 |
| --- | --- | --- | --- |
| 显式对象图 | 物体、属性、关系、位姿 | 可解释、易查询 | 依赖检测与跟踪 |
| 潜状态 | 神经网络 hidden state | 表达力强 | 难解释与调试 |
| 体素/占据地图 | 空间占据与可通行 | 适合导航 | 语义有限 |
| 事件日志 | 动作、事件、时间戳 | 因果清晰 | 状态查询需回放 |
| 混合表示 | 对象图 + 潜状态 + 日志 | 工程常用 | 一致性复杂 |

### 延迟效应

延迟效应常见来源：

1. **惯性**：车辆/机械臂停止需要距离和时间；
2. **流体/颗粒**：洒出、扩散、滚动持续；
3. **热力学**：温度慢慢变化；
4. **机械过程**：门缓慢关闭、机器启动延迟；
5. **社会/任务过程**：人请求处理后等待反馈。

处理方法：

- 维护事件队列与预计生效时间；
- 用短时动力学模型推进潜状态；
- 在状态中记录“已触发但未完成”的过程；
- 用观测校正预测，避免误差累积；
- 对长延迟保留摘要和触发证据。

### 因果建模

- 用动作作为干预变量：同一状态下执行不同动作，观察后果差异；
- 区分 exogeneous 事件（他人动作、环境变化）与自身动作；
- 用 do-calculus 思路或结构化因果图表达；
- 对反事实问题保存初始状态和动作序列；
- 避免在世界模型中把“常见的后续画面”误学为动作结果。

### 工程要点

- 给每个对象稳定 ID 和置信度，遮挡后保留但衰减；
- 对关键状态设置 TTL 或确认机制，防止旧状态永久存在；
- 状态变更写事件日志，便于回放和审计；
- 查询接口应区分“当前已知状态”和“推测状态”；
- 长 rollout 中定期锚定真实观测，减少漂移；
- 与 `world-model`、`cosmos` 结合时，生成模型负责外观，状态层负责一致性。

### 常见失败

| 现象 | 原因 | 修正 |
| --- | --- | --- |
| 物体出画后消失 | 没有持久对象状态 | 对象跟踪 + 存在概率 |
| 门反复开关 | 状态未写入或被观测覆盖 | 显式状态机与事件日志 |
| 推倒效果延迟错 | 动力学预测不足 | 延迟效应队列 + 物理先验 |
| 因果归因错 | 只看时间相关 | 反事实训练 + 动作干预 |
| 长 rollout 漂移 | 无锚定与回滚 | 周期观测校正 + 快照 |

### 面试追问链

1. **Q**：物体恒存性为什么难？
   **A**：模型只看到像素时容易把遮挡当作消失。需要稳定对象 ID、状态保留、存在概率和更新规则，才能在不可见期间维持合理状态。

2. **Q**：延迟物理效应为什么需要单独建模？
   **A**：动作后果可能不在下一帧完成。若只看短窗口，模型会把因果误判或提前结束状态，导致长时程预测错误。

3. **Q**：世界状态用显式对象图还是潜状态？
   **A**：显式图可解释、易查询但依赖感知；潜状态表达力强但难调试。工程常用混合表示，对象图管关键状态，潜状态承载细节动态。

4. **Q**：如何避免把相关误当因果？
   **A**：用动作作为干预变量，训练时采样反事实动作对，比较同状态下不同动作后果；同时保留事件日志和初始状态用于回放。

5. **Q**：为什么要支持状态回滚？
   **A**：策略评估和反事实推演需要从同一状态尝试不同动作；没有快照会导致 rollout 之间状态污染，评测不可比。

### 推荐学习资源

- [World Models (arXiv:1803.10122)](https://arxiv.org/abs/1803.10122)
- [Genie: Generative Interactive Environments (arXiv:2402.15319)](https://arxiv.org/abs/2402.15319)
- [NVIDIA Cosmos (arXiv:2402.17177)](https://arxiv.org/abs/2402.17177)
- [DreamerV3 (arXiv:2301.04104)](https://arxiv.org/abs/2301.04104)
- [A Path Towards Autonomous Machine Intelligence](https://openreview.net/forum?id=BZ5a1r-kVsf)

### 关联技能点

→ `world-model`、`cosmos`、`memory`、`memory`、`decision`、`traj-pred`

<!-- merge:world-model -->

## 并入：世界模型 rollout 漂移

### 技能概述

世界模型自回归 rollout 时，每一步预测误差都会成为下一步输入，误差可能指数放大或缓慢漂移。短程预测看起来很准，长程却产生物体变形、状态偏移和因果错乱。理解漂移来源、建立粗略误差界，并用重锚定、混合真实观测和短程规划控制漂移，是世界模型可用于决策的前提。

主线：**单步误差 → 自回归累积 → 状态分布偏移 → 漂移度量 → 重锚定与短程化**。

```mermaid
flowchart TD
    A[真实状态 s_t] --> B[模型预测 f_hat]
    B --> C[预测状态 s_hat_t+1]
    C --> D[误差 δ_t]
    D --> E[下一步输入 s_hat_t+1]
    E --> B
    F[真实观测重锚定] --> E
    G[短程 horizon 限制] --> B
```

### 核心机制

#### 1. 误差累积

若模型一步转移为 $\hat f$，真实转移为 $f$，局部误差有界：
$$
\|\hat f(s)-f(s)\|\le \epsilon
$$

若系统 Lipschitz 常数为 $L$，经过 $H$ 步粗略有：
$$
\|s_H-\hat s_H\|\lesssim \epsilon\frac{L^H-1}{L-1}
$$

当 $L>1$ 时误差指数放大；当 $L<1$ 时系统具有收缩性，漂移较小。这个界很粗，但解释了为什么接触/碰撞等不稳定动态最难预测。

#### 2. 漂移来源

- 模型函数误差：结构或参数不准。
- 观测误差：初始状态不完整。
- 分布偏移：预测状态离开训练分布。
- 隐状态误差： latent 变量累积偏差。
- 动作条件误差：动作执行与预测假设不一致。

#### 3. 度量

- 状态误差：MAE/RMSE，按时间步画出漂移曲线。
- 分布误差：FVD、MMD 或特征距离。
- 任务指标： rollout 生成轨迹的成功率是否下降。
- 临界事件：接触、碰撞、状态切换发生的时间是否偏移。

#### 4. 控制策略

- 缩短 rollout horizon，频繁用真实观测重锚定。
- Observation-conditioned rollout：每步以真实观测校正。
- Teacher forcing 与 scheduled sampling 结合训练。
- 误差模型/残差校正。
- 在规划中只使用短程预测，长程用搜索/记忆补全。

### 代码骨架

```python
def rollout_with_reanchor(model, obs, actions, horizon, reanchor_every=3):
    pred = []
    state = obs
    for t, a in enumerate(actions[:horizon]):
        if t > 0 and t % reanchor_every == 0:
            state = get_real_observation()  # 重锚定
        state = model.predict_next(state, a)
        pred.append(state)
    return pred
```

工程要点：
- 先画误差-步数曲线，再决定 horizon。
- 对接触事件单独统计时间偏移。
- 长程生成好看不代表可用于规划。
- 真机闭环验证是最终判据。

### 对比表

| 策略 | 漂移控制 | 成本 | 适用 |
|---|---:|---:|---|
| 短 horizon | 强 | 低 | 在线规划 |
| 重锚定 | 强 | 中 | 真机闭环 |
| Scheduled sampling | 中 | 中 | 训练阶段 |
| 残差校正 | 中高 | 中 | 模型偏差稳定 |
| 长程自回归 | 弱 | 低 | 生成演示 |

### 面试追问链

- **Q：为什么世界模型会漂移？** → 自回归把上一步误差带入下一步，且预测状态可能离开训练分布。
- **Q：Lipschitz 常数说明什么？** → 系统对扰动放大或收缩的速度，决定误差累积趋势。
- **Q：哪些动态最容易漂移？** → 接触、碰撞、摩擦切换和欠驱动平衡。
- **Q：FVD 低就说明可规划吗？** → 不一定，还要看状态误差、因果事件和任务成功率。
- **Q：重锚定为什么有效？** → 定期用真实观测替换预测状态，切断误差累积链。
- **Q：如何选择 rollout horizon？** → 用误差-步数曲线和下游任务指标确定可接受长度。

### 推荐学习资源

- [World Models (arXiv:1803.10122)](https://arxiv.org/abs/1803.10122)
- [Learning to Model the World (arXiv:2002.05180)](https://arxiv.org/abs/2002.05180)
- [NVIDIA Cosmos (arXiv:2402.17177)](https://arxiv.org/abs/2402.17177)
- [Model-Based RL 综述](https://arxiv.org/abs/1809.01515)

### 关联技能点

→ `world-model`、`wfm`、`model-rl`、`sim2real`、`sim2real`、`closed-loop-eval`

<!-- merge:world-model -->

## 并入：交互式世界仿真

### 技能概述

交互式世界仿真不是“生成一段好看的视频”，而是生成一个能对动作作出一致反馈、可被策略闭环调用的环境。模型接收当前观测与动作，预测下一观测/状态/奖励，并把结果实时送回策略，形成 observation-action-feedback 回路。它常用于无法低成本真实交互的场景：自动驾驶长尾、机器人大规模 rollout、虚拟试炼与反事实推演。

主线是：**初始状态 → 动作条件预测 → 观测反馈 → 状态记忆 → 一致性/真实性校准**。

```mermaid
flowchart TD
    O[当前观测] --> W[世界模型]
    A[策略动作] --> W
    W --> O2[下一观测/状态]
    O2 --> P[策略 π(a|o)]
    P --> A
    W --> M[隐状态记忆]
    M --> W
```

### 关键要点

- **动作条件性**：环境变化必须来自动作与状态，而不是视频模型自由发挥；同一动作在相似状态下应产生可重复结果。
- **闭环稳定**：单步预测看似合理，闭环多步可能漂移、重复或崩坏；需要状态记忆、锚定观测和一致性约束。
- **实时性**：策略控制频率要求推理延迟低，常用蒸馏、缓存、低分辨率潜空间或异步执行。
- **状态可恢复**：环境应暴露可保存/回滚的隐状态，便于 rollout、回放和评测。
- **真实性边界**：生成式世界模型可能产生视觉合理但物理错误的反馈，不能无条件替代物理引擎或真实环境。
- **奖励/任务接口**：除观测外，还需提供成功判定、碰撞/违规信号和 ODD 边界，才能服务 RL 与规划。

### 与视频生成/传统仿真对比

| 维度 | 视频生成 | 交互式世界仿真 | 传统物理引擎 |
| --- | --- | --- | --- |
| 目标 | 视觉真实片段 | 动作可控闭环 | 物理正确 |
| 输入 | 文本/图像 | 状态 + 动作 | 状态 + 控制 |
| 输出 | 视频 | 下一观测/奖励/状态 | 下一状态 |
| 反馈一致性 | 弱要求 | 核心要求 | 强物理约束 |
| 速度 | 可离线 | 需近实时 | 通常快 |
| 风险 | 视觉伪影 | 闭环漂移、物理错 | 视觉/长尾不足 |

### 系统组件

1. **感知编码器**：把图像/视频编码为潜状态；
2. **动作接口**：连续控制、离散技能或语言动作的统一表示；
3. **动力学预测器**：潜空间预测下一状态；
4. **解码器**：生成下一观测或传感器信号；
5. **记忆模块**：保存历史、地图与任务上下文；
6. **奖励/验证器**：给策略可优化信号；
7. **安全监控**：检测越界、幻觉和不合理反馈。

### 评测

- **单步一致性**：给定状态和动作，下一观测是否符合物理常识；
- **多步稳定性**：长 rollout 是否漂移或崩坏；
- **动作响应性**：不同动作是否产生可区分的合理变化；
- **反事实一致性**：同一初始状态不同动作的结果是否符合因果；
- **闭环任务成功率**：策略在生成环境中训练后能否迁移；
- **真实性校准**：生成反馈与真实传感器数据的差距；
- **延迟/吞吐**：是否满足目标控制频率。

### 工程要点

- 用真实数据或物理仿真校准关键反馈，例如碰撞、制动距离和接触；
- 对长序列加入锚定帧、地图约束或检索记忆，减少漂移；
- 训练时显式采样反事实动作，避免模型只学“主轨迹”；
- 把不可信区域标记为 UNKNOWN，不要让策略在幻觉区域过度优化；
- 与物理引擎混合：物理负责硬约束，生成模型负责视觉与长尾外观；
- 与 `genesis`、`cosmos`、`domain-rand` 联合构建训练栈。

### 面试追问链

1. **Q**：交互式世界仿真和普通视频生成的区别是什么？
   **A**：前者必须对动作作出一致、可重复、闭环稳定的反馈，并输出策略可用的状态/奖励；后者只需视觉上合理，不保证因果和长期一致性。

2. **Q**：为什么闭环比单步预测难？
   **A**：单步误差会在闭环中被策略利用并累积，导致状态漂移或奖励 hacking。闭环要求模型在分布偏移后仍保持因果一致，并有状态记忆和约束。

3. **Q**：如何评测世界模型是否可用？
   **A**：看动作响应性、反事实一致性、多步稳定、闭环任务成功率，以及生成反馈与真实环境的校准程度，而不是只看视频清晰度。

4. **Q**：生成式世界模型能替代物理引擎吗？
   **A**：在视觉丰富、长尾场景生成上有优势，但不能天然保证物理正确。安全关键任务仍需物理约束、真实数据校准或混合架构。

5. **Q**：实时性不够怎么办？
   **A**：用潜空间预测、模型蒸馏、低分辨率生成、异步 rollout、动作分块和缓存；同时在训练中考虑延迟，避免部署时策略分布不匹配。

### 推荐学习资源

- [World Models (arXiv:1803.10122)](https://arxiv.org/abs/1803.10122)
- [NVIDIA Cosmos (arXiv:2402.17177)](https://arxiv.org/abs/2402.17177)
- [Genie: Generative Interactive Environments (arXiv:2402.15319)](https://arxiv.org/abs/2402.15319)
- [Genesis 官方仓库](https://github.com/Genesis-Embodied-AI/Genesis)
- [DreamerV3 (arXiv:2301.04104)](https://arxiv.org/abs/2301.04104)

### 关联技能点

→ `cosmos`、`genesis`、`driving-fm`、`domain-rand`、`rl-lib`、`decision`
