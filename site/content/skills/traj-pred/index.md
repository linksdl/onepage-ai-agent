+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "轨迹预测"
skill_id = "traj-pred"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-14"
updated_at = "2026-12-14 00:09"
version = 8
description = "轨迹预测：多模态轨迹生成、地图先验融合、交互建模与评估指标（ADE/FDE），含公式、对比表与面试追问链。"
math = true
+++

# 轨迹预测

> **等级**：进阶 ｜ **子领域**：预测与决策 ｜ **技能 ID**：`traj-pred`

## 技能概述

自动驾驶要预判周围车辆/行人未来几秒的轨迹，才能安全规划。难点是**多模态**——未来有多种可能（前车可能直行也可能变道），不能只给一条平均轨迹（平均线可能落在车道中间这种不可能的位置）。主流方法生成多条候选轨迹并打分，融合地图先验（车会沿车道走）与交互建模（车之间互相影响）。

主线：**问题定义 → 多模态表示 → 地图/交互建模 → 方法演进 → 评估**。

```mermaid
flowchart TD
    A[历史轨迹<br/>周围目标] --> B[上下文编码]
    C[地图先验 HD Map] --> B
    D[交互 目标间关系] --> B
    B --> E[多模态轨迹生成<br/>K条候选+概率]
    E --> F[打分/选最可能]
    F --> G[下游规划决策]
    E --> H[评估 ADE/FDE/minFDE]
```

## 问题与多模态

输入：目标历史轨迹 $(x_t,y_t)_{t\le t_0}$、自车状态、地图；输出：未来 $T$ 步轨迹 $(x_{t+i},y_{t+i})$。因为未来不确定，**多模态输出**是关键：预测 $K$ 条轨迹 $\{(\hat\tau_k,p_k)\}$ 及各自概率，而不是一条。常用**混合密度网络（MDN）**输出高斯混合参数，或 anchors/候选点 + 分类打分。

## 地图与交互建模

- **地图先验**：车道拓扑（见 `hd-map`）强约束车辆轨迹——车大概率沿车道中心线行驶。把车道中心线/可行驶区域编码进模型（如 LaneGCN 从车道图取特征）显著提升精度；
- **交互建模**：目标间相互影响（跟车、让行、并道博弈）。用**注意力**（见 `tf-attention`）建模目标间关系，或图网络（见 `gnn`），或社会力模型。

## 方法演进

- **物理/经典模型**：恒速/恒加速度、卡尔曼滤波（见 `kalman`）——简单基线；
- **深度学习**：LSTM encoder-decoder（社交 LSTM）、Transformer（时空注意力）、 based on 锚点/heatmap；
- **生成式/多模态**：CVAE、扩散模型生成多条轨迹（见 `diffusion`）、Transformer 自回归；
- **端到端联合**：感知-预测-规划一体（见 `e2e-ad`）。

| 方法 | 特点 |
| --- | --- |
| 恒速/KF | 简单基线、短期准 |
| LSTM/Transformer | 学习复杂模式 |
| 生成式多模态 | 覆盖多种未来 |
| 地图增强 | 精度显著提升 |

## 评估

- **ADE（Average Displacement Error）**：预测轨迹与真值逐点 L2 的平均；
- **FDE（Final Displacement Error）**：终点误差；
- 多模态用 **minADE/minFDE**（取与真值最接近那条候选的误差），或考虑概率的 **neg log-likelihood**；
- 还有按交互/场景细分（路口、并道）。

## 代码：多模态输出概念

```python
import torch, torch.nn as nn
# 概念：模型输出 K 条轨迹 + 每条概率（Gaussian Mixture 简化）
def gaussian_mixture_nll(pred_trajs, probs, gt, sigma=1.0):
    # pred_trajs: [B,K,T,2], probs:[B,K], gt:[B,T,2]
    dist2 = ((pred_trajs - gt.unsqueeze(1)) ** 2).sum(-1)        # [B,K,T]
    neg_logp = dist2.mean(-1) / (2*sigma**2) - torch.log(probs + 1e-8)
    return neg_logp.min(dim=1)[0].mean()                          # 用最接近的模式

# K=6 条候选，minFDE 评估取终点最近者
```

## 面试追问链

- **Q：为什么轨迹预测要多模态？** → 未来有多种合理可能，单条平均轨迹可能落在不可能的位置（如两车道中间）。
- **Q：地图先验为什么重要？** → 车辆大概率沿车道走，车道拓扑强约束，显著提精度（见 `hd-map`）。
- **Q：怎么建模目标间交互？** → 注意力/图网络建模目标关系（跟车/让行/博弈），见 `tf-attention`/`gnn`。
- **Q：ADE 和 FDE 区别？** → ADE 是全程逐点平均误差，FDE 是终点误差；minADE/minFDE 用于多模态。
- **Q：恒速模型为什么是重要基线？** → 短期预测相当准且零成本，新方法必须显著超过它才有价值。
- **Q：扩散模型怎么做轨迹预测？** → 把轨迹生成当去噪过程，采样多条未来轨迹，天然多模态。
- **Q：轨迹预测和规划的关系？** → 预测给出他车未来，规划据此决策自车轨迹（见 `decision`/`path-planning`）。
- **Q：预测的不确定性怎么处理？** → 多模态输出+概率，规划做鲁棒决策（考虑多种未来），见 `e2e-ad`。

<!-- course-full-migration:autodrive:轨迹预测理论与实战课程-6e0a8a03 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20231020-轨迹预测理论与实战课程 · 第一章

Autonomy Pipeline
Perception Prediction Planning Control
自动驾驶之心 1

Autonomy Pipeline
Perception
• Camera
• LiDAR
• Radar
Prediction Planning Control
by Manuel Silverio
自动驾驶之心
2

Autonomy Pipeline
Perception
• Tracking
• position,
velocity,
yaw ...
Prediction Planning Control
自动驾驶之心
3

Autonomy Pipeline
Perception Prediction Planning Control
by Abbas Sadat 自动驾驶之心 4

Autonomy Pipeline
Perception Prediction Planning Control
自动驾驶之心 5

Autonomy Pipeline
Perception Prediction Planning Control
自动驾驶之心
6

Introduction and Motivation
• Introduction:
• use past and current observed traffic scenes
• traffic scene consists of road network,
traffic participants, etc.
• predict the future behavior of target agents
• Motivation:
• an essential step in the pipeline
of an autonomous driving vehicle
• help autonomous driving vehicles
to plan their future actions
• prevent potential accidents
自动驾驶之心 7

Formulation of the Marginal Trajectory Prediction
自动驾驶之心
8

Input of the Prediction Pipeline
自动驾驶之心
9

Input of the Prediction Pipeline
自动驾驶之心
10

1. Agent-Agent Interaction Module
• learn the relationships between agents
2.   Agent-Lane Interaction Module
• learn the relationships between agents and lane
segments
3.  Temporal Processing Module
• capture the temporal information of
each agent
4.  Multi-modal Future Output Module
• output multimodal trajectories for
each agent
11
Modules of the Prediction Pipeline
自动驾驶之心

Output of the Prediction Pipeline
Marginal  Prediction
Joint  Prediction
by Qiao Sun
自动驾驶之心
12

Physics-based Method
13

Physics-based Method
14

Physics-based Method
15自动驾驶之心

Physics-based Method
• Pros:
• high computational efficiency
• based on clear physical principles
• more interpretable than data-
driven methods
• Cons:
• disregarding map factors
• disregarding  interactions with
other objects
• influenced by tracking stability
16
自动驾驶之心

1. Vehicle State Estimation:
• Position
• Velocity
• Yaw
• Yaw rate
• Etc.
2. Map Matching:
• Locate the vehicle's position
on the HD-Map.
• Based on its heading and
position, determine the
current lane the vehicle is in.
Rule-based Method
By Qingkai Wei
17自动驾驶之心

3. Identify Potential Lanes:
• Predict potential lanes, using the
vehicle’s current state
• If it’s approaching an intersection and
slowing down, it might turn.
• If it's in the middle of the lane and
maintaining a steady speed, it might
continue straight.
Rule-based Method
4. Trajectory Generation:
• Stay in its lane:
• A function of its current state
and the current lane's curvature.
• Change lanes or make a turn:
• A function of its current state
and the current and target
lane’s curvature
• Adjust the velocity and heading based
on the curvature and vehicle dynamics.
By Eunsan Jo
By Jinxin Liu 18

5. Integrate Multiple Predictions:
• Generate a trajectory for
each potential lane
• Assign a probability to each trajectory
• A probabilistic distribution over
the predicted trajectories
Rule-based Method
By Eunsan Jo
6. Consider Other Factors:
• traffic rules,
• traffic signals,
• behaviors of surrounding vehicles
• Etc.
19
自动驾驶之心

Rule-based Method
Assign a Probability
• Evaluate speed
• Evaluate distance to lane
• Evaluate traffic conditions
• Evaluate traffic rules and signs
20
自动驾驶之心

Pros:
• Simplicity: human-defined, easier to understand
• Low Computational Complexity
• Real-Time Capability
• Reliability: reliably in known, specific scenarios
• Ease of Adjustment: easier to alter rules
Cons:
• Rigidity: do not adapt to unseen situations
• Limited Scope: hard to capture complex behaviors
• Expertise Required: require deep domain knowledge
• Poor Scalability: increasing scenarios escalate rules
rapidly
21
自动驾驶之心
Rule-based Method

ML-based Method
22
自动驾驶之心

ML-based Method
23
自动驾驶之心
by Yulia Gavrilova

ML-based Method
24
自动驾驶之心
by Yulia Gavrilova

ML-based Method
25
自动驾驶之心
by Alakh Sethi

ML-based Method
• Feature Vector Construction
• Distance Metric
• Find K Nearest Neighbors
• Predict Future Trajectory:
• Ensemble Methods
26
自动驾驶之心
by Aishwarya Singh

ML-based Method
by Chaya
27
自动驾驶之心

Pros:
• Data-Driven: learn the patterns of trajectories,
• Generalizability: generalize better to unseen data
• Complexity Handling: capture complex relationships
in data
• Automatic Feature Learning: learn important features
for prediction, eliminating the need for manual feature
engineering
• Adaptability: updated more easily than rule-based
models
• Ensemble Methods
Cons:
• Data Dependency
• Interpretability
• Computational Overhead
• Overfitting Risk
28
自动驾驶之心
ML-based Method
By Ajitesh Kumar

DL-based Method
29
自动驾驶之心

Motion Forecasting Dataset
Key Features:
• High Resolution
• Map Information
• Multi-Agent Interactions
自动驾驶之心
30

Motion Forecasting Dataset
Data Components:
• Trajectory Data
• Scene Metadata
• Labels and Targets
• Map Data
31
自动驾驶之心

Motion Forecasting Dataset
SEGMENT DURATION
5 seconds
SCENARIOS
324557
SCENARIO ELEMENT
2D, bird-eye-view centroid
of each tracked object
HD maps
A still frame from one of the motion
forecasting sequences
32
自动驾驶之心

Motion Forecasting Dataset
https://eval.ai/web/challenges/challenge-page/454/leaderboard/1279
33自动驾驶之心

<!-- course-full-migration:autodrive:轨迹预测理论与实战课程-b3d1d4f5 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20231020-轨迹预测理论与实战课程 · 第二章

Methods
自动驾驶之心 1

Methods
自动驾驶之心 2

Traffic Scene Representation
Scene-Centric & Agent-Centric
By Gorkay Aydemir
自动驾驶之心 3

Traffic Scene Representation
Scene-Centric & Agent-Centric
Scene-Centric Representation
•Advantages:
• Global Perspective: provide a
unified view of the entire scene,
helping to capture global context
and patterns.
• Simplified Computation:
Encoding all information of the
scene relative to a fixed reference
point.
•Disadvantages:
• Overlooking of Individualized
Information: the model might
overlook individual differences.
Agent-Centric Representation
•Advantages:
• Personalized Representation:
Each agent has its own reference
frame, which can better capture
individual behaviors.
•Disadvantages:
• Complexity: performing rotation
and translation for each can
increase computational complexity.
• Lack of Global Perspective: Since
each agent operates within its own
reference frame, models might lack
a holistic view of the entire scene.
自动驾驶之心 4

Traffic Scene Representation
Scene-Centric & Agent-Centric
• Divide the traffic scene into a set of
local regions, where each local region
is centered at one modeled agent.
• Represent agent motions and lanes by
vectors
• Local Encoder extracts features in
rotated coordinate frames;
• Global Interactor utilizes the difference
between coordinate frames for
learning
Translation Invariance and –
Rotation Invariance in space
By Zikang Zhou
自动驾驶之心 5

Traffic Scene Representation
Scene-Centric & Agent-Centric
By Zikang Zhou
自动驾驶之心 6

Traffic Scene Representation
Scene-Centric & Agent-Centric
By Zikang Zhou
• Entities in the current traffic scene are
normalized in a reference frame,
which is determined by a target
agent’s position and heading at the
current time step
• The “current time step” shifts
according to the system time. All
entities of the traffic scene need to be
re-normalized based on the up-to-
date reference frames
• Recompute all time steps’ encodings
even though the observation windows
largely overlap
自动驾驶之心 7

Traffic Scene Representation
Query-Centric
By Zikang Zhou
• Set up a local spacetime coordinate
system for each entity:
• Encode query in local spacetime
coordinate systems
• Compute relative spatial-temporal
positional embeddings
• Incorporate the relative positional
embeddings into the key and value
elements in the attention layers
8自动驾驶之心

2.1 Traffic Scene Representation
By Jiyang Gao
9自动驾驶之心

Rasterized traffic Scene
Real traffic Scene
2.1.2Rasterized representation
2.1 Traffic Scene Representation
10
自动驾驶之心

Vectorized traffic Scene Real traffic Scene
2.1.3 Vectorized representation
2.1 Traffic Scene Representation
11
自动驾驶之心

1. Agent-Agent Interaction Module
• learn the relationships between agents
2.   Agent-Lane Interaction Module
• learn the relationships between agents and lane
segments
3.  Temporal Processing Module
• capture the temporal information of
each agent
4.  Multi-modal Future Output Module
• output multimodal trajectories for
each agent
12
2.2- 2.4 Modules of the Prediction Pipeline
自动驾驶之心
12

2.2 Temporal Processing Module
1D CNN
自动驾驶之心
13

2.2 Temporal Processing Module
1D CNN
自动驾驶之心
14

2.2 Temporal Processing Module
1D CNN
• Temporal Structure - 1D CNNs are
designed to capture patterns in sequences
over time.
• Local Dependencies - Through sliding
windows, 1D CNNs can recognize short-
term relationships within sequences.
• Sequence Invariance - Convolution
operations search for repeated patterns
throughout the sequence.
• Hierarchical Feature Learning - Multiple
convolutional layers capture temporal
features at different levels of granularity.
• Time Series Regularities - 1D CNNs
detect periodicities and trends in time
series data.
• Parameter Sharing - The same
convolutional kernel is shared across
the entire input sequence, making the
model compact and reducing the risk
of overfitting.
• Automatic Feature Engineering -1D
CNNs automatically learn important
temporal features from the data,
eliminating the need for manual
feature extraction.
自动驾驶之心
15

2.2 Temporal Processing Module
2.2.1 RNN
By HaoZhang
自动驾驶之心
16

自动驾驶之心
17
2.2 Temporal Processing Module
2.2.2 LSTM
By HaoZhang
17

2.2 Temporal Processing Module
2.2.2.3 GRU
By HaoZhang
自动驾驶之心
18

2.2 Temporal Processing Module
2.2.2.3 GRU
19
自动驾驶之心

2.2 Temporal Processing Module
1D CNN:
1.Local Feature Extraction: detect local
temporal patterns within a trajectory through
the convolutional filters.
2.Computational Efficiency: Parallel
processing makes 1D CNNs faster for
training and inference.
3.Lacking recurrent structures, but more
stable during training.
Combined Use in Trajectory
Prediction
1. Hybrid Strength: Using 1D CNNs for
feature extraction followed by GRUs for
sequence modeling can provide both local
feature sensitivity and long-term dependency
modeling.
.
1D CNN vs GRU
GRU :
1.Long-term Dependencies: Gating
mechanisms allow them to remember
or forget information, making them apt
for capturing long-term relationships in
data.
2.Sequential Information: Process
data in a sequence, making them
inherently sensitive to the order of data
points in a trajectory
3.Variable Sequence Length:
Naturally handle sequences of varying
lengths, allowing them to handle
trajectories of different lengths without
needing padding
20
自动驾驶之心

2.2.3 Attention Mechanism
Query, key and Value 1.Query (Q) - Request:
• Represents the current item or position we're
focusing on.
• make a request to find related information from the
rest of the data.
• Which parts of the data are most relevant or similar
to this specific item or position?
2.Key (K) - Index/Reference:
• Acts as an index or reference for each item in the
dataset.
• compute a similarity score with the Query,
determining how much attention should be paid to
a particular item.
3.Value (V) - Content/Payload:
• Contains the actual information or content of each
item in the dataset.
• Once attention scores are computed using Query
and Key, these scores are used to weight the
Values, producing the final attention output.
21

2.2.3 Transformer/ Self-Attention
2.2Temporal Processing Module
22

2.2 Temporal Processing Module
2.2.3 Transformer/
Self-Attention
23自动驾驶之心

2.2 Temporal Processing Module
By Jay Alammar
2.2.3 Transformer/ Self-Attention
24自动驾驶之心

By Jay Alammar
2.2 Temporal Processing Module
2.2.3 Transformer/ Self-Attention
25自动驾驶之心

2.2 Temporal Processing Module
2.2.3 Multi-head Self-Attention
By Jay Alammar
26自动驾驶之心

2.2 Temporal Processing Module
2.2.3 Self-Attention
By Jay Alammar
27自动驾驶之心

2.2 Temporal Processing Module
2.2.3 Self-Attention Positional
Encoding
28自动驾驶之心
By Jay Alammar

2.2 Temporal Processing Module
https://zhuanlan.zhihu.com/p/454482273
• represent the absolute position of a token
in the sequence
• consistent relative position/distance of
tokens
In cases of varying sequence lengths
• represent sentence lengths that the
model
has never seen
2.2.3 Self-Attention
Positional Encoding
29自动驾驶之心

2.2 Temporal Processing Module
2.2.3 Positional Encoding
30自动驾驶之心

2.2 Temporal Processing Module
2.2.3 Self-Attention
31自动驾驶之心
By Jay Alammar

2.3 – 2.4 Interactions between entities
1. Cross-Attention
1.Decoder Self-Attention Module:
1. Query (Q): output of the previous layer of the
decoder.
2. Key (K): output of the previous layer of the decoder.
3. Value (V):  the output of the previous layer of the
decoder.
.
1.Encoder-Decoder Attention Module:
1. Query (Q): output of the decoder's self-attention
module.
2. Key (K): encoder's output.
3. Value (V): encoder's output.
32自动驾驶之心

1. Cross-Attention
Cross Attention:
allows one set of sequences (like the output of a decoder) to
focus on another set of sequences (like the output of an
encoder).
1.Query (Q):
1. What it is: Representations of one sequence
2. What it represents: Requests for information.
"Which part of the other sequence is most relevant to
the “query” sequence?“
2.Key (K):
1. What it is: Representations of another sequence
2. What it represents: Labels for the information stored
in the values. Determine how much focus the queries
should put on the corresponding values.
3.Value (V):
1. What it is: Like keys
2. What it represents: actual information content from
the other sequence.
2.3 – 2.4 Interactions between entities
33自动驾驶之心

2. Query, key and Value in
Trajectory Prediction
Temporal Processing
• Q: Timestamp t
• K&V: Timestamp 1~t-1
Agent-Lane Interaction
• Q: Target Agent
• K&V: Map elements
Agent-Agent Interaction
• Q: Target Agent
• K&V: Other Agents
34自动驾驶之心
2.3 – 2.4 Interactions between entities

35自动驾驶之心
3.Torch.nn.MultiheadAttention
2.3 – 2.4 Interactions between entities

36自动驾驶之心
3. Torch.nn.MultiheadAttention
1.query:
1. Shape: (N,L,Eq ) when batch_first=True
2. Description: Query embeddings. Eq  is the
query embedding dimension embed_dim.
1.value:
1. Shape (N,S,Ev) when batch_first=True
2. Description: Value embeddings. Where S is
the source sequence length, N is the batch
size, and Ev  is the value embedding dimension
vdim.
2.key:
1. Shape: (N,S,Ek ) when batch_first=True
2. Description: Key embeddings. Where S is the
source sequence length and Ek  is the key
embedding dimension kdim.
1.key_padding_mask:
1. Shape: (N,S) for batched query
2. Description: A mask indicating which
elements within key to ignore for the
purpose of attention (i.e., treated as
"padding").
2.attn_mask:
1. Shape: (L,S)
2. Description: A 2D mask preventing
attention to certain positions. L is the
target sequence length, and S is the
source sequence length.
3.Attention outputs:
1. Shape: (N,L,E) when batch_first=True
2. Description: Outputs of the attention
mechanism
2.3 – 2.4 Interactions between entities

37自动驾驶之心 By Alexander
4. Social LSTM
2.3 – 2.4 Interactions between entities

38自动驾驶之心
5. Conv Social Pooling
2.3 – 2.4 Interactions between entities

By Ting Chen
6. Rasterized Method
39自动驾驶之心
2.3 – 2.4 Interactions between entities

By Nemanja Djuric
40自动驾驶之心
6. Rasterized Method
2.3 – 2.4 Interactions between entities

• Pros:
• Intuitive Visual Information: Provides a rich
pixel-level visual context, enabling the model to
directly recognize and learn various visual
patterns.
• Simplified Data Fusion: Facilitates the easy
integration of data into a unified pixel space.
• Compatibility with Modern Deep Learning
Architectures: The pixel-level format is well-
suited for Convolutional Neural Networks
(CNNs), which excel at processing image data.
• Cons:
• High Computational: Especially for
high-resolution data, there's a need for
more storage and computational power.
• Resolution Constraints:  A higher
resolution can lead to increased
computational demands, while a lower
one might result in loss of details.
• Potential Information Loss:
Converting to a pixel format might lead
to the loss of some information.
6. Rasterized Method: Pros & Cons
41自动驾驶之心
2.3 – 2.4 Interactions between entities

2.3 – 2.4 Interactions between entities
7. Graph Method
42自动驾驶之心
By Ming Liang

2.5 Anchor
2.5.1.1 Anchor-based: Target Point
TNT
43自动驾驶之心
By Hang Zhao

2.5 Anchor
2.5.1.2 Anchor-based: path
Lane-Graph-Traversals
44自动驾驶之心
By Nachiket Deo

2.5 Anchor
2.5.1.3 Anchor-based: Intention
MultiPath
45自动驾驶之心
By Yuning Chai

2.5.1.3 Anchor-based: Intention
MultiPath
2.5 Anchor
46自动驾驶之心
By Yuning Chai

2.5 Anchor
2.5.2.1 Anchor-free
47自动驾驶之心

2.5 Anchor
2.5.2.2 Anchor-free: learnable Anchor
QCNet
48自动驾驶之心
By Zikang Zhou

2.5 Anchor
2.5.2.2 Anchor-free: learnable Anchor
MultiPath++
49自动驾驶之心
By Balakrishnan

2.6 Loss Function
自动驾驶之心
2.6.1.1 Regression
Loss: MSE, MAE &
Smooth L1
50

2.6 Loss Function
自动驾驶之心 51
MSE (L2)
• differentiable
• provide stable gradients
• capture more model bias
information
• sensitive to outliers
MAE (L1)
• robust to Outliers
• non-differentiable there
Smooth L1 Loss
• combination of robustness and
stability
• less sensitive to outliers than
MSE
• offer robustness, and provides
stable, differentiable gradients
unlike MAE.
2.6.1.1 Regression
Loss: MSE, MAE &
Smooth L1

2.6 Loss Function
自动驾驶之心
52
2.6.1.1 Regression
Loss: MSE, MAE &
Smooth L1

2.6 Loss Function
2.6.1.2
Regression
Loss:
Gaussian NLL Loss
自动驾驶之心
53

2.6 Loss Function
2.6.1.2
Regression
Loss:
Laplace NLL Loss
自动驾驶之心 54

2.6 Loss Function
By Zikang Zhou
2.6.1.2 Regression Loss:  Gaussian & Laplace NLL Loss
自动驾驶之心 55

2.6 Loss Function
By Fabian Dablander
2.6.1.3 Regression Loss:  Gaussian NLL
with Non-zero Correlation Coefficient
自动驾驶之心 56
自动驾驶之心

57
自动驾驶之心
2.6 Loss Function
2.6.1.3 Regression Loss:  Gaussian NLL
with Non-zero Correlation Coefficient

58
自动驾驶之心
2.6 Loss Function
2.6.1.3 Regression Loss:  Gaussian NLL with Non-zero Correlation Coefficient

59自动驾驶之心
59
2.6 Loss Function
2.6.2 Mixture Density Network:
Multi-modal Future Output Module
• N Modes:
•"N" represents the number of modes
• Indicate the different possible behaviors or
scenarios in the prediction.
• Each mode corresponds to a specific
trajectory, potentially involving different
interactions, speeds, or directions.
• Probability Representation:
• Each trajectory in multimodal prediction is
associated with a probability
• Indicate the likelihood of it belonging to the
corresponding mode.
• These probabilities can be used to measure
the relative likelihood of different modes.

60
自动驾驶之心
2.6 Loss Function
2.6.2 Mixture Density Network:
Multi-modal Future Output Module

2.6 Loss Function
2.6.3 Winner Takes All Strategy
Pros:
• Sparsity and Generalization:focus on
learning the most relevant features,
thereby improving generalization.
• Avoid Averaging Effect:optimize all
Gaussian components could result in a
model that averages among multiple
possible future paths
• Gradient Optimization:make gradient
updates more stable and efficient
• Mode Selection:determine which
Gaussian component (or future path) is
most worthy of attention.
61
自动驾驶之心

2.6 Loss Function
2.6.4 Classification Loss
62
自动驾驶之心

2.6 Loss Function
2.6.4 Classification Loss
63
自动驾驶之心

2.6 Loss Function
2.6.5 Kinematic Constraints Loss
64
自动驾驶之心

Constraints:
• Acceleration
• Lateral Acceleration
• Jerk
• Curvature
• Curvature rate
65
自动驾驶之心
2.6 Loss Function
2.6.5 Kinematic Constraints Loss

2.6 Loss Function
2.6.6 Collision Constraints Loss
By Stéphanie Lefèvre
66
自动驾驶之心

67
自动驾驶之心
2.6 Loss Function
2.6.6 Collision Constraints Loss

2.6 Loss Function
2.6.7 Temporal Consistency Loss
68
自动驾驶之心

• Best-predicted trajectory
• the one that has the minimum endpoint
error from the K forecasted trajectories
• minADE (Minimum Average Displacement Error)
• measures the L2 distance in meters between the
best-predicted trajectory and the ground-truth trajectory
averaged over all future time steps
• minFDE (Minimum Final Displacement Error)
• measures the error at the final future time step
• MR (Miss Rate)
• the ratio of scenarios where the distance
between the ground‐truth endpoint and the best‐
predicted endpoint is above 2meters.
2.7 Metrics
69
自动驾驶之心
2.7.1 General Metrics

By Zikang Zhou 70
自动驾驶之心
2.7 Metrics
2.7.1 General Metrics

By Zikang Zhou
71
自动驾驶之心
2.7 Metrics
2.7.1 General Metrics

By Zikang Zhou
72
自动驾驶之心
2.7 Metrics
2.7.1 General Metrics

73
自动驾驶之心
2.7 Metrics
2.7.2 Metrics in different
road scenarios

By Jianyu Chen
74
自动驾驶之心
2.7 Metrics
2.7.3 Metrics in different actions

By Boris Ivanovic
75
自动驾驶之心
2.7 Metrics
2.7.4 Metrics in different
interactions

by Basma
76
自动驾驶之心
2.7 Metrics
2.7.4 Metrics in different
interactions

<!-- course-full-migration:autodrive:轨迹预测理论与实战课程-7d5df52d -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20231020-轨迹预测理论与实战课程 · 第三章

3.1 Introduction to Graph-structured Data
自动驾驶之心 1
Graph-structured data
• Represented in the form of a graph.
• Consist of nodes (or vertices) and
edges connecting these nodes.
• Particularly effective for representing
complex networks of relationships or
interactions.
3.1.1 Graph-structured data

自动驾驶之心 2
Nodes (Vertices)
•Represent the entities or objects in the graph.
•Each node can have its own set of attributes or
features
• which could be numerical, categorical, or even high-
dimensional data (like embeddings)
Edges
•Edges represent the connections or relationships
between the nodes.
•Edges can be undirected (representing a two-way
relationship) or directed (indicating a one-way
relationship).
•They can also have attributes or weights, which can
represent the strength or capacity of the connection.
3.1.1 Graph-structured data
3.1 Introduction to Graph-structured Data

自动驾驶之心 3
Characteristics
1. Irregular Structure:
Unlike regular data structures like arrays or
matrices, graphs do not have a fixed shape or
size, and their topology can vary significantly.
2. Relational Information:
Graphs inherently capture the relationships
between entities, which is crucial for many
applications where interactions between elements
are important.
3.1.2 Characteristics & Examples of
Graph-structured data
3. Dynamic Nature:
Graphs can be dynamic, meaning nodes and
edges can be added or removed over time. This
is common in social networks, where new users
join, friendships form, or in transportation
networks with changing routes.
3.1 Introduction to Graph-structured Data

Examples
Social Networks: Where individuals are
nodes and their connections (friendships,
followers) are edges.
Biological Networks: Like protein-protein
interaction networks, where nodes are
proteins and edges represent interactions
between them.
Communication Networks: Like the
internet or telephone networks, where nodes
are devices or switches, and edges are the
communication links.
3.1.2 Characteristics & Examples of
Graph-structured data
自动驾驶之心 4
3.1 Introduction to Graph-structured Data

Nodes’ features of Agents
1. Displacement vector
2. Velocity
3. Speed
4.   Heading
5. Type
6. Etc.
Nodes’ features of HDMap
1. Displacement vector
2. Length of lane
3. Heading(Sines/cosines)
4. Curvature
5. Type
6. Etc.
Vectorized traffic Scene
Real traffic Scene
5
3.2.1 Nodes’ features of graph traffic scenes
3.2 Graph-structured Data in Trajectory Prediction
自动驾驶之心

Edges’ features between Agents
1. Relative position
2. Distance
3. Relative velocity
4. Relative speed
5. relative heading
(Sines/cosines)
6. TTC
7. Etc.
Edges’ features between
Agents and Hdmap
1. Relative position
2. Distance
3. relative heading
4. TTC
5. Etc.
6
3.2.2 Edges’ features of graph traffic scenes
3.2 Graph-structured Data in Trajectory Prediction
Vectorized traffic Scene
Real traffic Scene
自动驾驶之心

自动驾驶之心 7
3.3.1 GNN Concept and Computation Flow: process structured data as
graphs and capture complex relationships and patterns between nodes
3.3 Introduction to GNN (Graph Neural Networks)

自动驾驶之心 8
3.3 Introduction to GNN (Graph Neural Networks)
3.3.1 GNN Concept and Computation Flow: process structured data as
graphs and capture complex relationships and patterns between nodes

自动驾驶之心 9
3.3.2 Message Passing and Message Aggregation
3.3 Introduction to GNN (Graph Neural Networks)

自动驾驶之心 10
3.3.2 Message Passing and Message Aggregation
3.3 Introduction to GNN (Graph Neural Networks)

自动驾驶之心 11
3.3.2 Node representation update and global pooling (opt)
3.3 Introduction to GNN (Graph Neural Networks)

自动驾驶之心 12
3.3.2 Node representation update and global pooling (opt)
3.3 Introduction to GNN (Graph Neural Networks)

自动驾驶之心 13
Graph: model pairwise relations (edges) between objects
(nodes).
data.x: Node feature matrix with shape [num_nodes,
num_node_features]
data.edge_index: Graph connectivity in COO format with shape
[2, num_edges] and type torch.long
data.edge_attr: Edge feature matrix with shape [num_edges,
num_edge_features]
data.y: Target to train against (may have arbitrary shape), e.g.,
node-level targets of shape [num_nodes, *] or graph-level
targets of shape [1, *]
3.4.1 PyG Data: described by an instance of torch_geometric.data.Data
3.4 Introduction to PyG (Pytorch Geometric)

自动驾驶之心 14
3.4.1 PyG Data
3.4 Introduction to PyG (Pytorch Geometric)

自动驾驶之心 15
3.4.1 PyG Data
3.4 Introduction to PyG (Pytorch Geometric)

自动驾驶之心 16
3.4.1 PyG Data
3.4 Introduction to PyG (Pytorch Geometric)

自动驾驶之心 17
3.4.1 PyG Data: scatter
3.4 Introduction to PyG (Pytorch Geometric)

自动驾驶之心 18
3.5.1 Introduction to GCN: Graph Convolutional Network
3.5 Introduction to GNN (Graph Neural Network)

自动驾驶之心 19
3.5.1 GCN
3.5 Introduction to GNN (Graph Neural Network)
1. Message Passing
• involves each node receiving
information from its neighboring
nodes.
• achieved in the formula through
the adjacency matrix A^, which
represents the connections
between nodes in the graph.
• refers to each node receiving
feature information from its
neighbors (as well as itself, due to
self-connections).
2. Message Aggregation
• combines all the received messages
(features) into a consolidated
representation.
• multiplying with the normalized
adjacency matrix D^−1/2 A^D^−1/2 ,
where D^ is the degree matrix.
• effectively aggregates the features of
each node's neighbors, taking into
account the degree of each node to
prevent overemphasis on features
from nodes with high degrees.

自动驾驶之心 20
3.5.1 GCN: Graph Convolutional Network
3.5 Introduction to GNN (Graph Neural Network)
3. Node Representation Update
• based on the aggregated features.
• achieved by multiplying the
aggregated features with the weight
matrix W(l).
•
• a linear transformation in traditional
neural networks. Subsequently, a
nonlinear activation function σ (like
ReLU) is applied to obtain the
representation for the next layer.

自动驾驶之心 21
3.5 Introduction to GNN (Graph Neural Network)
3.5.2 Theory& Examples of GCN
The graph convolutional operator from the "Semi-supervised Classification with
Graph Convolutional Networks" paper.
Theory of GCN:
learn a function that aggregates features from a node’s
local neighborhood (its directly connected neighbors) as
well as the node's own features, transforming these
aggregated features into a new set of features.
1.Local Connectivity and Weight Sharing: GCNs
achieve weight sharing through aggregation over local
neighborhoods, which is crucial for graph data since
nodes can have an arbitrary number of neighbors,
unlike the fixed-size receptive fields in traditional
convolutional networks.
2.Spatial Domain Convolution: GCNs perform
convolution directly in the spatial domain, where each
node's new features are obtained by aggregating
transformed features (via a weight matrix) from its
neighbors and itself.
3.Spectral Graph Theory: The derivation of GCNs is
rooted in spectral graph theory, particularly in the eigen-
decomposition of the graph Laplacian.
Derivation of the GCN Formula:
• Derived by simplifying the spectral decomposition of
the graph Laplacian. Specifically:
• The original Laplacian is defined as L=D−A, where A
is the adjacency matrix, and D is the degree matrix.
• Spectral decomposition of the Laplacian involves
finding the eigenvalues and eigenvectors of L.
• To simplify computation, GCNs do not use L directly
but instead use a normalized version
D^−1/2 A^D^−1/2 , where A^=A+I and D^ is the
degree matrix of A^.
• In this way, GCNs can approximate the eigen-
decomposition of the Laplacian with a simple linear
model while preserving the locality and global
properties of the eigenvectors.
• It accounts for local neighborhood information in the
graph structure and, by learning to encode these
local patterns.

22
3.5.2 Theory& Examples of GCN
3.5 Introduction to GNN (Graph Neural Network)
自动驾驶之心

23
3.5.2 Theory& Examples of GCN
3.5 Introduction to GNN (Graph Neural Network)
自动驾驶之心

自动驾驶之心 24
3.5 Introduction to GNN (Graph Neural Network)
3.5.2 Codes of GCN

自动驾驶之心
25
3.5 Introduction to GNN (Graph Neural Network)
3.5.3 Codes of GCN
• A simple graph with nodes A, B, and C.
• There is an edge from A to B. Node A
has features [1, 2], and the edge weight
is 0.5. Therefore, the message sent
from A to B will be [0.5, 1.0], which is
the product of [1, 2] and 0.5.
• There is also an edge from C to B.
Node C has features [3, 4] with no edge
weight.
• To aggregate the features at node B,
we will compute the sum of the
messages from A and C. The result will
be [3.5, 5.0], which is the sum of [0.5,
1.0] (from A) and [3, 4] (from C).

自动驾驶之心 26
3.5.4 Introduction to GAT: Graph Attention Networks; Mathematical Principles of GAT
3.5 Introduction to GNN (Graph Neural Network)
Mathematical Principles of GAT:
1.Attention Mechanism:
• the heart of GAT is the attention
mechanism
• which allows nodes to weigh the
importance of their neighbors' features
differently
2. Weighted Feature Aggregation:
• Each node computes a set of attention
coefficients that indicate the importance
of the features of its neighbors.
• These coefficients are used to perform
a weighted aggregation of the features.

自动驾驶之心 27
3.5.4 Introduction to GAT: Graph Attention Networks; Mathematical Principles of GAT
3.5 Introduction to GNN (Graph Neural Network)

自动驾驶之心 28
3.5.4 Introduction to GAT: Graph Attention Networks; Mathematical Principles of GAT
3.5 Introduction to GNN (Graph Neural Network)
3. Multi-Head Attention Mechanism:
• By using multi-head attention, GATs
can capture hidden relationships
between nodes in different
representational subspaces.
4. Effective Feature Fusion:
• GATs not only focus on the features of
neighbor nodes but also effectively
combine the features of neighbors with
those of the central node, enhancing
the efficiency of feature fusion.
Graph Attention Networks (GATs)
provide a more flexible approach to processing
each node in graph-structured data through the
attention mechanism.
1. Adaptive Neighbor Weights:
• the attention mechanism allows each node to
assign different weights to the importance of its
neighboring nodes.
• the network can learn to decide which
neighbors are more important and thus give
varying levels of attention during feature
aggregation.
2. Flexibility and Adaptability:
• adapt to various graph structures because they
do not rely on a fixed structure of the graph,
regardless of the number of neighbors it has.

自动驾驶之心 29
3.5.5 Codes of GAT
3.5 Introduction to GNN (Graph Neural Network)

自动驾驶之心 30
3.5.5 Codes of GAT
3.5 Introduction to GNN (Graph Neural Network)

自动驾驶之心 31
3.5.6 EdgeConv
3.5 Introduction to GNN (Graph Neural Network)

<!-- course-full-migration:autodrive:轨迹预测理论与实战课程-ae39258e -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20231020-轨迹预测理论与实战课程 · 第四章

4.1 VectorNet
自动驾驶之心 1
4.1.1 Traffic Scene Representation

4.1 VectorNet
自动驾驶之心 2
4.1.2 Subgraph Feature Extraction

4.1 VectorNet
自动驾驶之心 3
4.1.3 Globalgraph Feature Extraction

4.2 LaneGCN
自动驾驶之心 4
4.2.1 Overall Architecture

4.2 LaneGCN
自动驾驶之心 5
4.2.1 Overall Architecture

4.2 LaneGCN
自动驾驶之心 6
4.2.2 MapNet & LaneGCN

4.2 LaneGCN
自动驾驶之心 7
4.2.2 MapNet & LaneGCN

4.2 LaneGCN
自动驾驶之心 8
4.2.3 FusionNet

4.2 LaneGCN
自动驾驶之心 9
4.2.4 Prediction Header

4.2 LaneGCN
自动驾驶之心 10
4.2.5 Loss

4.2 LaneGCN
自动驾驶之心 11
4.2.6 Detailed Architecture

4.3 Home
4.3.1 Overall Architecture
自动驾驶之心 12

4.3 Home
4.3.2 Sampling Algorithm
自动驾驶之心 13

4.3 Home
4.3.2 Sampling Algorithm
自动驾驶之心 14

4.4 GoHome
4.4.1 Introduction
自动驾驶之心 15

4.4 GoHome
4.4.2 Details
自动驾驶之心 16

4.4 GoHome
4.4.3 Visualization
自动驾驶之心 17

4.5 THOMAS
4.5.1 Introduction
自动驾驶之心 18

4.5 THOMAS
4.5.1 Introduction
自动驾驶之心 19

4.5 THOMAS
4.5.2 Visualization
自动驾驶之心 20

4.6 HiVT
4.6.1 Overview
自动驾驶之心 21

4.6 HiVT
4.6.2 A2A& L2A
自动驾驶之心 22

4.6 HiVT
4.6.3 Temporal Dependency& Global Interaction Module
自动驾驶之心 23

<!-- course-full-migration:autodrive:轨迹预测理论与实战课程-9dbc3eba -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20231020-轨迹预测理论与实战课程 · 第五章

5.1 README
自动驾驶之心 1
5.1.1 Getting Started

5.1 README
自动驾驶之心 2
https://www.argoverse.org/av1.html#forecasting-link
5.1.2 Data Download

5.2 Argo
自动驾驶之心 3
5.2.1 API
https://github.com/argoverse/argoverse-api

5.2 Argo
自动驾驶之心 4
https://github.com/argoverse/argoverse-api/blob/master/argoverse/map_representation/map_api.py
5.2.1 API
https://github.com/argoverse/argoverse-api

5.2 Argo
自动驾驶之心 5
https://github.com/argoverse/argoverse-api/blob/master/argoverse/map_representation/lane_segment.py5.2.1 API

5.2 Argo
自动驾驶之心 6
https://github.com/argoverse/argoverse-api/blob/master/demo_usage/argoverse_forecasting_tutorial.ipynb
https://github.com/argoverse/argoverse-api/blob/master/argoverse/data_loading/argoverse_forecasting_loader.py
https://github.com/argoverse/argoverse-api/blob/master/demo_usage/competition_forecasting_tutorial.ipynb
4. participate in Argo motion forecasting challenge
1. get started with the Argoverse maps:
https://github.com/argoverse/argoverse-api/blob/master/demo_usage/argoverse_map_tutorial.ipynb
3. a simple tutorial that will show you how to interact with the Argoverse-
forecasting dataset using argo python package
2. load argoverse forecasting data
5.2.2 Tutorial

5.3 Training
自动驾驶之心 7
python train.py --root /path/to/dataset_root/ --embed_dim 645.3.1 Introduction

5.3 Training
自动驾驶之心 8
5.3.2 DataModule

5. HiVT
9
5.3.3 Dataset
自动驾驶之心

5.3 Training
自动驾驶之心 10
5.3.3 Dataset:
process_argoverse

5.3 Training
自动驾驶之心 11
5.3.3 Dataset: process_argoverse

5.3 Training
自动驾驶之心 12
5.3.4 Dataset: get_lane_features

5.3 Training
自动驾驶之心 13
5.3.4 Dataset: get_lane_features

5.3 Training
自动驾驶之心 14
5.3.4 LightningModule: HiVT

5.3 Training
自动驾驶之心 15
5.3.4.1 LightningModule: HiVT: Init

5.3 Training
自动驾驶之心 16
5.3.4.2 LightningModule: HiVT: forward

5.3 Training
自动驾驶之心 17
5.3.4.3 LightningModule: HiVT: training& validation step

5.3 Training
自动驾驶之心 18
5.3.4.4 LightningModule: HiVT - Optimizers

5.3 Training
自动驾驶之心 19
5.3.5.1 HiVT: LocalEncoder

5.3 Training
自动驾驶之心 20
5.3.5.1 HiVT: LocalEncoder

5.3 Training
21
5.3.5.2 HiVT: LocalEncoder: AAEncoder

5.3 Training
自动驾驶之心 22
5.3.5.2 HiVT: LocalEncoder: AAEncoder

5.3 Training
自动驾驶之心 23
5.3.5.2 HiVT: LocalEncoder: AAEncoder

5.3 Training
自动驾驶之心 24
5.3.5.2 HiVT: LocalEncoder: AAEncoder

5.3 Training
自动驾驶之心 25
5.3.5.3 HiVT: LocalEncoder: TemporalEncoder

5.3 Training
自动驾驶之心 26
5.3.5.3 HiVT: LocalEncoder : TemporalEncoder

5.3 Training
自动驾驶之心
27
5.3.5.4 HiVT: LocalEncoder: ALEncoder

5.3 Training
自动驾驶之心
28
5.3.5.4 HiVT: LocalEncoder: ALEncoder

5.3 Training
自动驾驶之心
29
5.3.5.4 HiVT: LocalEncoder: ALEncoder

5.3 Training
自动驾驶之心
30
5.3.5.4 HiVT: LocalEncoder: ALEncoder

5.3 Training
自动驾驶之心
31
5.3.6 HiVT:
GlobalEncoder

5.3 Training
自动驾驶之心 32
5.3.6 HiVT: GlobalEncoder

5.3 Training
33
5.3.7 HiVT: MLPDecoder

<!-- course-full-migration:autodrive:自动驾驶轨迹预测小班课-第一-二期-5be222e9 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250519-自动驾驶轨迹预测小班课（第一&二期） · 、【第一章轨迹预测基础模块】第一章轨迹预测基础模块

Trajectory Prediction and ML Planner
for Autonomous Driving
Paul and Thomas

01 Anchor Module: PBP
02 Transformer: MTR
03 Joint Prediction
Chapter 1 CONTENTS

01
Anchor Module

1.1 Frenet Frame
1 Anchor Module

1 Anchor Module
1.1 Frenet Frame

1.2 Anchor Module
1.1 Frenet Frame

1.2 Anchor Module
1.1 Frenet Frame

1 Anchor Module
2. Semantics?
3. Shortcomings?
1. Types?

1 Anchor Module
2. High level intention:
•     Left/ Right Turn
•     Go Straight
3. Shortcomings:
• Lack of vertical modality
1. Path Anchor
1.2 Path Anchor

1 Anchor Module
3. Shortcomings:
• Lack of vertical modality
4. Methods?
1.2 Path Anchor

1 Anchor Module
4. Methods:
• Generate Path anchors
with vertical semantics.
1.2 Path Anchor

1 Anchor Module
?
?
?1
2
3
Good minfde but?1
Pros and cons
1.3 PBP

Map-compliant trajectories
Lane-changing trajectories
Offroad predictions1
2
3
1 Anchor Module
1.3 PBP

1 Anchor Module
1.3 PBP

1 Anchor Module
1.3 PBP

1 Anchor Module
1.3 PBP

1 Anchor Module
1.3 PBP

1 Anchor Module
1.3 PBP

1 Anchor Module
1.3 PBP

1Anchor Module
1.3 PBP

1 Anchor Module
1.3 PBP

Map-compliant trajectories
Lane-changing trajectories
Offroad predictions1
2
3
1 Anchor Module

2 Transformer

2 Transformer
Input representation ?1
Scene context encoding with local transformer encoder ?2
2.1 MTR Encoder

Input representation1
Scene context encoding with
local transformer encoder
2
• Vectorized representation
• PointNet (MLP + MaxPooling)
• Multi-head attention layer
• Local self-attention
• K-nearest neighbor algorithm
• Find k closest polylines for each
query polyline.
2 Transformer
2.1 MTR Encoder

Scene context encoding with
local transformer encoder
2 • Local self-attention
2 Transformer
2.1 MTR Encoder

2 Transformer
2.2 MTR Dense Future Prediction

Dense future prediction
for future interactions
3
• Existing methods:
• Focus on Interactions over past trajectories while ignoring
the interactions of future trajectories
• MTR:
• Densely predict both future trajectories and velocities of all agents
• Encode the agents’ future states to enhance the agents features
• This auxiliary task provides additional future context information to the decoder
network
• Facilitating the model to predict more scene-compliant future trajectories for the
interested agent.
2 Transformer 2.2 MTR Dense Future Prediction

2 Transformer
• Generate intention points as the prior knowledge
• Each intention point represents an implicit motion mode that considers both
motion direction and velocity
2.3 Anchor: static intention point

2.3 Decoder: Global intention localization: static intention query
• What does the static intention query
represent?
• How to model the intention query?
• Why introduce this variable into the
network?
2 Transformer

• Model each static intention query as
the learnable positional embedding
of the intention point
• Each intention point represents a
motion mode that considers both
motion direction and velocity
What does the static intention
query represent?
How to model the intention query?
2 Transformer
2.3 Decoder: Global intention localization: static intention query

2 Transformer
• Each intention query takes charge of
predicting trajectories for a specific
motion mode
• Narrow down the uncertainty of future
trajectory by utilizing different intention
queries for different motion modes
• Stabilizes the training process and
facilitates predicting multimodal
trajectories
Why introduce the static intention
query into the network?
2.3 Decoder: Global intention localization: static intention query

2 Transformer
2.4 Decoder: Local movement refinement: dynamic searching
query
• Global intention localization only provides rough static intention
points. How can the quality of motion query/ trajectory be improved?

2 Transformer
2.4 Decoder: Local movement refinement: dynamic searching query
Local movement refinement
• Aims to complement with
global intention localization
• Iteratively gathering fine-
grained trajectory features for
refining the trajectories
• Adaptively probe trajectory
features for each motion mode.

2 Transformer
2.4 Decoder: Local movement refinement: dynamic searching
query
How to model the dynamic searching
query
• Initialized with its corresponding
intention point
•Position embedding of a spatial point
•Dynamically updated according to the
predicted trajectory in each decoder
layer

2 Transformer
2.5 Attention module with motion query pair: Self Attention
Why use self-attention here?

2 Transformer
2.5 Attention module with motion query pair: Self Attention
Why use self-attention here?
• Propagate information among
different motion intentions (mode)
• Improve the diversity of multiple
modes.

2 Transformer
Why use cross-attention here?
2.5 Attention module with motion query pair: Cross-Attention

2 Transformer
Why use cross-attention here?
• aggregating features from agent features A
• aggregating features from map features M
2.5 Attention module with motion query pair: Cross-Attention

2 Transformer
• Querying map features from a trajectory-aligned local regions
• Implemented by collecting L polylines whose centers are closest
to the predicted trajectory
2.5 Attention module with motion query pair: Map collection Module

2 Transformer
• Memory-efficient
• Enables to continually focus on latest local context
information for iterative motion refinement
2.5 Attention module with motion query pair: Map collection Module

2 Transformer
2.5 Multimodal motion prediction with Gaussian Mixture Model
• Aprediction head to Cj for generating future trajectories
• Represent the distribution of predicted trajectories with Gaussian
Mixture Model (GMM) at each time step

2 Transformer
2.5 Training Loss
1. Auxiliary loss - Dense future prediction: L1 regression loss
2. Gaussian regression loss: negative loglikelihood loss
• selects one closest motion query pair as positive Gaussian
component for optimization: winner takes all
• the selection is implemented by calculating the distance
between each intention point and the endpoint of GT trajectory

2 Transformer
2.6 MTR Decoder: Summary

2 Transformer
2.7 Ablation Study: Different components in MTR

2 Transformer
2.8 Qualitivative results: Scenarios of Interactions

2 Transformer
2.8 Qualitivative results: Scenarios of Interactions

07
交互一致性

3. Loss of Joint Prediction
3.1 Agent WTA

3. Loss of Joint Prediction
3.2 Scene WTA

3. Loss of Joint Prediction

Q&A

## 推荐学习资源

- [Social LSTM 论文](https://arxiv.org/abs/1606.07503)
- [LaneGCN 论文](https://arxiv.org/abs/2005.02549)
- [nuScenes 预测基准](https://www.nuscenes.org/)

## 关联技能点

→ `hd-map`、`gnn`、`tf-attention`、`diffusion`、`decision`、`path-planning`

