+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "图神经网络"
skill_id = "gnn"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "图神经网络：消息传递框架、GCN/GAT/GraphSAGE、图注意力与readout、过平滑问题与图分类任务，含公式、对比表、代码与面试追问链。"
math = true
+++

# 图神经网络

> **等级**：进阶 ｜ **子领域**：深度学习 ｜ **技能 ID**：`gnn`

## 技能概述

图神经网络（GNN）处理**不规则结构数据**——分子、社交网络、知识图谱、交通路网、点云。CNN 处理网格（图像）、RNN 处理序列，GNN 处理图（节点+边）。核心机制是**消息传递**：每个节点聚合邻居信息更新自己的表示，堆叠多层就能捕捉多跳结构信息。GCN/GAT/GraphSAGE 是三大经典模型。

主线：**为什么需要图 → 消息传递框架 → GCN/GAT/GraphSAGE → 读出与任务 → 过平滑与改进**。

```mermaid
flowchart TD
    A[图数据 G=V,E<br/>节点特征X/邻接A] --> B[消息传递 MPNN]
    B --> B1[聚合 Aggregate<br/>收集邻居消息]
    B1 --> B2[更新 Update<br/>融合自身+邻居]
    B2 --> C{经典模型}
    C --> C1[GCN<br/>归一化邻接 谱域]
    C --> C2[GAT<br/>注意力权重 学习重要性]
    C --> C3[GraphSAGE<br/>采样聚合 可扩展]
    C1 & C2 & C3 --> D[节点表示]
    D --> D1[节点分类]
    D --> D2[图分类 readout/pool]
    D --> D3[链接预测]
    C1 & C2 & C3 --> E[问题: 过平滑/过挤压]
```

## 消息传递框架

GNN 的统一视角是 **MPNN（Message Passing Neural Network）**，分两步：
$$\mathbf{m}_v^{(l)}=\bigoplus_{u\in\mathcal{N}(v)}\phi\big(\mathbf{h}_v^{(l)},\mathbf{h}_u^{(l)},\mathbf{e}_{vu}\big),\qquad \mathbf{h}_v^{(l+1)}=\psi\big(\mathbf{h}_v^{(l)},\mathbf{m}_v^{(l)}\big)$$
$\oplus$ 是可置换不变的聚合（求和/均值/max，保证节点编号无关），$\phi$ 生成消息、$\psi$ 更新状态。堆叠 $L$ 层，节点能看到 $L$ 跳邻居。

## 经典模型

**GCN（图卷积网络）**：对邻接矩阵加自环并归一化，做对称归一化聚合：
$$H^{(l+1)}=\sigma\big(\tilde D^{-1/2}\tilde A\tilde D^{-1/2}H^{(l)}W^{(l)}\big)$$
本质是谱域图卷积的一阶近似，归一化防止度数大的节点主导。

**GAT（图注意力网络）**：为每条边学一个注意力系数 $\alpha_{vu}=\mathrm{softmax}_u(\mathrm{LeakyReLU}(\mathbf{a}^\top[W\mathbf{h}_v\|W\mathbf{h}_u]))$，聚合时按权重加权求和。能区分邻居重要性、不依赖图结构、可归纳（inductive）。

**GraphSAGE**：对邻居**固定采样**（而非全邻居），用 mean/LSTM/pooling 聚合，解决大图全批次内存爆炸，支持**归纳式**学到新节点的表示（工业大规模图首选）。

| 模型 | 聚合 | 特点 |
| --- | --- | --- |
| GCN | 归一化邻接均值 | 简单、转导式、依赖图结构 |
| GAT | 学习注意力加权 | 区分邻居重要性、可归纳 |
| GraphSAGE | 采样+聚合 | 可扩展到超大图、归纳式 |

## 读出与任务

- **节点级**：节点分类（如引文分类），直接用节点表示；
- **边级**：链接预测（推荐、知识图谱补全），用两端表示的点积/双线性；
- **图级**：图分类（分子性质），需 **readout/pooling** 把节点表示聚成图表示：sum/mean/max、Set2Set、或层次化 pooling（DiffPool）。要用**求和/均值**等置换不变操作。

## 过平滑与改进

GNN 层数不能太深：层数多了所有节点表示趋同（**过平滑 over-smoothing**），因为反复平均邻居信息。还有**过挤压**（瓶颈层信息丢失）。改进：残差/跳跃连接（JKNet、GCNII）、归一化、DropEdge、图结构重连。**图Transformer**（Graphormer）用全局注意力缓解过平滑。

## 代码：PyTorch Geometric

```python
import torch
from torch_geometric.nn import GCNConv, GATConv, global_mean_pool
from torch_geometric.data import Data

# 图：4节点，边 (0-1,1-2,2-3)
edge_index = torch.tensor([[0,1,1,2,2,3],[1,0,2,1,3,2]], dtype=torch.long)
x = torch.randn(4, 16)
data = Data(x=x, edge_index=edge_index)

from torch_geometric.nn import GCNConv
conv = GCNConv(16, 32)
h = conv(data.x, data.edge_index)      # 消息传递一层
print(h.shape)                          # [4, 32]

# 图分类：多层 + readout
h = torch.relu(GCNConv(16, 32)(data.x, edge_index))
g = global_mean_pool(h, batch=torch.zeros(4, dtype=torch.long))  # [1,32]
```

## 面试追问链

- **Q：GNN 和 CNN 的区别？** → CNN 处理规则网格（固定邻居），GNN 处理不规则图（邻居数可变），靠置换不变的聚合。
- **Q：消息传递为什么要用置换不变聚合？** → 节点编号是任意的，聚合结果不能依赖邻居顺序。
- **Q：GCN 为什么做对称归一化？** → 防止度数大的节点特征主导聚合，稳定训练。
- **Q：GAT 相比 GCN 优势？** → 学习边权重区分邻居重要性，不依赖固定图结构、可归纳。
- **Q：GraphSAGE 为什么能处理大图？** → 固定采样邻居而非全连接展开，控制每层计算量，支持小批量。
- **Q：什么是过平滑？** → 层数过多时节点表示趋同、失去区分度，需残差/JK 等缓解。
- **Q：怎么做图级表示？** → readout/pooling（sum/mean/max/层次pooling），必须置换不变。
- **Q：GNN 有哪些应用？** → 分子性质预测、推荐、交通预测、知识图谱、点云分割（见 `kg`/`gnn`）。

## 推荐学习资源

- [PyTorch Geometric 文档](https://pytorch-geometric.readthedocs.io/)
- [GCN 论文](https://arxiv.org/abs/1609.02907)
- [GAT 论文](https://arxiv.org/abs/1710.10903)
- [GraphSAGE 论文](https://arxiv.org/abs/1706.02216)

## 关联技能点

→ `kg`、`transformer`、`embedding`、`cv-det`、`diffusion`

