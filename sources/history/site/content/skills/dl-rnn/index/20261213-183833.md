+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "循环神经网络"
skill_id = "dl-rnn"
level = "基础"
status = "learning"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 18:38"
version = 3
description = "循环神经网络：序列建模与隐状态、RNN cell 公式、BPTT 与梯度消失/爆炸、LSTM 三门与记忆元、GRU 重置/更新门、双向与深层 RNN、困惑度。以动手学深度学习循环网络章节为主体，含公式、图、代码与面试追问链。"
math = true
+++

# 循环神经网络（RNN）

> **等级**：基础 ｜ **子领域**：深度学习 ｜ **技能 ID**：`dl-rnn`

## 技能概述

循环神经网络（RNN）为**序列数据**设计：它引入"隐状态"保存历史信息，让模型输出依赖此前见过的所有输入——这与 CNN/MLP 假设样本相互独立截然不同。但朴素 RNN 的长程依赖被梯度消失摧毁，LSTM/GRU 用门控机制解决了这一问题。动手学深度学习从隐状态讲到困惑度，再到 LSTM/GRU/seq2seq。

```mermaid
flowchart TD
    A[输入序列 x1..xT] --> B[RNN 单元<br/>h_t = f Wxh·x_t + Whh·h_{t-1}]
    B --> C[隐状态 h_t<br/>携带历史]
    C -->|下一步| B
    C --> D[输出 o_t]
    B --> E{长序列?}
    E -->|梯度消失| F[LSTM<br/>三门+记忆元 c_t]
    E -->|梯度消失| G[GRU<br/>重置门+更新门]
    F --> H[双向/深层RNN]
    G --> H
    H --> I[seq2seq 编码器-解码器]
```

## 隐状态与 RNN 公式

普通 MLP 对输入 $x_t$ 的输出只依赖当前输入。RNN 增加一个**隐状态** $\mathbf{h}_t$，它是"对迄今为止所见序列的摘要"：

$$\mathbf{h}_t=\phi(\mathbf{W}_{hh}\mathbf{h}_{t-1}+\mathbf{W}_{xh}\mathbf{x}_t+\mathbf{b}_h),\qquad \mathbf{o}_t=\mathbf{W}_{ho}\mathbf{h}_t+\mathbf{b}_o$$

**权重共享**是 RNN 的核心：$\mathbf{W}_{hh},\mathbf{W}_{xh}$ 在所有时间步复用，使参数量与序列长度无关，并能泛化到不同长度的序列。隐状态递归地把历史压缩进固定大小的向量。

**语言模型**用 RNN 预测下一个 token：给定 $x_t$ 预测 $x_{t+1}$，用交叉熵损失。衡量语言模型好坏用**困惑度（perplexity）** $=e^{\text{交叉熵}}$，越低越好——直觉上是"预测下一个词时的平均分支数"。

## BPTT 与梯度消失

RNN 用**随时间反向传播（BPTT）**训练：把网络沿时间展开成一个深网络，从损失反向穿过各时间步。隐状态对过去输入的依赖是反复乘 $\mathbf{W}_{hh}$：

$$\frac{\partial \mathbf{h}_T}{\partial \mathbf{h}_1}\approx\prod_{t=2}^{T}\mathbf{W}_{hh}\,\mathrm{diag}(\phi')$$

这个连乘若谱半径 $<1$ 就指数衰减（**梯度消失**），$>1$ 就爆炸。所以朴素 RNN 记不住长距离依赖。**截断 BPTT**（只反传固定步数）是工程折中，控制计算与范围；训练 RNN 通常用**梯度裁剪**防爆炸——先算梯度全局范数 $\|g\|$，若超过阈值 $\theta$ 就把梯度按 $\theta/\|g\|$ 等比缩放（$g\leftarrow \frac{\theta}{\|g\|}g$），保证参数不会一步跳飞。梯度消失则需要 LSTM/GRU 的结构性改造。

## LSTM：三门 + 记忆元

LSTM（Hochreiter & Schmidhuber）引入独立的**记忆元** $\mathbf{c}_t$ 和三个门：

$$
\begin{aligned}
\mathbf{i}_t&=\sigma(\mathbf{W}_{xi}\mathbf{x}_t+\mathbf{W}_{hi}\mathbf{h}_{t-1}+\mathbf{b}_i) &&\text{输入门}\\
\mathbf{f}_t&=\sigma(\cdots) &&\text{忘记门}\\
\mathbf{o}_t&=\sigma(\cdots) &&\text{输出门}\\
\tilde{\mathbf{c}}_t&=\tanh(\mathbf{W}_{xc}\mathbf{x}_t+\mathbf{W}_{hc}\mathbf{h}_{t-1}+\mathbf{b}_c) &&\text{候选记忆}\\
\mathbf{c}_t&=\mathbf{f}_t\odot\mathbf{c}_{t-1}+\mathbf{i}_t\odot\tilde{\mathbf{c}}_t &&\text{记忆更新}\\
\mathbf{h}_t&=\mathbf{o}_t\odot\tanh(\mathbf{c}_t) &&\text{隐状态}
\end{aligned}
$$

关键设计：记忆元用**加法**更新（$\mathbf{f}_t\odot\mathbf{c}_{t-1}+\dots$）而非 RNN 的反复相乘，forget 门接近 1 时可让旧记忆几乎无损穿过——梯度能沿"恒定误差传送带"长距离流动，根治梯度消失。

## GRU：更轻的门控

GRU（Cho et al.）把 LSTM 的三门简化为**重置门** $\mathbf{r}_t$ 和**更新门** $\mathbf{z}_t$，不维护单独的记忆元：

$$\tilde{\mathbf{h}}_t=\tanh(\mathbf{W}_{xh}\mathbf{x}_t+\mathbf{W}_{hh}(\mathbf{r}_t\odot\mathbf{h}_{t-1})+\mathbf{b}),\qquad \mathbf{h}_t=\mathbf{z}_t\odot\mathbf{h}_{t-1}+(1-\mathbf{z}_t)\odot\tilde{\mathbf{h}}_t$$

更新门控制"保留多少旧状态 vs 用新状态替换"，重置门控制"计算候选时忽略多少过去"。GRU 参数更少、训练更快，效果常与 LSTM 相当。

## 双向 / 深层 / seq2seq

- **双向 RNN**：正向和反向各跑一条 RNN，隐状态拼接，让每个位置同时看到过去和未来（适合非因果任务，如词性标注）。
- **深层 RNN**：堆叠多层，底层学低级特征、高层学抽象，能力更强但更难训。
- **编码器-解码器（seq2seq）**：编码器把输入序列压成**上下文向量** $c$（常用最后一步隐状态），解码器以 $\langle$sos$\rangle$ 为首个输入、以 $c$ 为初始隐状态，逐步生成输出序列——机器翻译、摘要的经典框架。训练时用 **teacher forcing**（每步喂真实目标词而非上一步预测），稳定但存在"暴露偏差"（推理时看不到真实前文）；推理时用贪心搜索或束搜索（见 `decode-strategy`）。

**带注意力的 seq2seq**：固定长度的上下文向量记不住长句。Bahdanau 注意力让解码器每一步都**重新从编码器所有时刻的隐状态里按相关性加权取信息**——用对齐模型（一个前馈网络，带非线性）算解码器隐状态与编码器各步隐状态的分数，softmax 成权重，加权得到该步上下文向量。相比点积注意力，Bahdanau 借助非线性对齐模型；它是把注意力引入 NMT 的开创工作（详见 `tf-attention`）。

## 代码

```python
import torch, torch.nn as nn

lstm = nn.LSTM(input_size=100, hidden_size=128, num_layers=2, batch_first=True)
x = torch.randn(32, 20, 100)            # batch, seq_len, input
out, (h_n, c_n) = lstm(x)               # out: (32,20,128)

gru = nn.GRU(100, 128, batch_first=True)
birnn = nn.GRU(100, 128, bidirectional=True, batch_first=True)
```

## 面试追问链

- **Q：RNN 为什么能处理变长序列？** → 权重跨时间共享，同一套参数作用任意长度。
- **Q：RNN 为什么记不住长距离依赖？** → BPTT 中隐状态反复乘 $\mathbf{W}_{hh}$，连乘导致梯度消失/爆炸。
- **Q：LSTM 怎么解决？** → 记忆元 $c_t$ 的加法更新（forget gate 控制保留），梯度可沿"恒定误差传送带"长距离流动。
- **Q：LSTM 三个门？** → 输入门（写入多少新信息）、忘记门（保留多少旧记忆）、输出门（暴露多少记忆到隐状态）。
- **Q：GRU 和 LSTM 区别？** → GRU 两门（重置/更新）、无独立记忆元，参数更少、训练更快，效果常相当。
- **Q：困惑度是什么？** → $e^{\text{交叉熵}}$，语言模型"预测下一个词时的有效分支数"，越低越好。
- **Q：双向 RNN 能用在哪、不能用在哪？** → 可用于编码（看全文），不能用于语言模型/自回归生成（预测第 t 词时不能看到右侧未来），且变长序列双向 padding 更难对齐。
- **Q：梯度裁剪怎么做、防什么？** → 算梯度全局范数，超阈值就按 θ/‖g‖ 等比缩放，防梯度爆炸导致参数一步跳飞。
- **Q：seq2seq 的 teacher forcing 与暴露偏差？** → 训练喂真实目标词更稳定，但推理时无真实前文，分布不一致即暴露偏差；可用 scheduled sampling 缓解。
- **Q：注意力为什么能改善 seq2seq？** → 固定上下文向量有长句瓶颈；Bahdanau 注意力让解码每步从编码器全部隐状态动态加权取信息，用非线性对齐模型打分。

<!-- course-full-migration:hands-on-ml:start -->
## 第10章 循环神经网络

```python
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import torch
import torch.nn as nn

# 导入数据集
data = np.loadtxt('sindata_1000.csv', delimiter=',')
num_data = len(data)
split = int(0.8 * num_data)
print(f'数据集大小：{num_data}')
# 数据集可视化
plt.figure()
plt.scatter(np.arange(split), data[:split], color='blue', 
    s=10, label='training set')
plt.scatter(np.arange(split, num_data), data[split:], color='none', 
    edgecolor='orange', s=10, label='test set')
plt.xlabel('X axis')
plt.ylabel('Y axis')
plt.legend()
plt.show()
# 分割数据集
train_data = np.array(data[:split])
test_data = np.array(data[split:])
```

```text
数据集大小：1000
```

```python
# 输入序列长度
seq_len = 20
# 处理训练数据，把切分序列后多余的部分去掉
train_num = len(train_data) // (seq_len + 1) * (seq_len + 1)
train_data = np.array(train_data[:train_num]).reshape(-1, seq_len + 1, 1)
np.random.seed(0)
torch.manual_seed(0)

x_train = train_data[:, :seq_len] # 形状为(num_data, seq_len, input_size)
y_train = train_data[:, 1: seq_len + 1]
print(f'训练序列数：{len(x_train)}')

# 转为PyTorch张量
x_train = torch.from_numpy(x_train).to(torch.float32)
y_train = torch.from_numpy(y_train).to(torch.float32)
x_test = torch.from_numpy(test_data[:-1]).to(torch.float32)
y_test = torch.from_numpy(test_data[1:]).to(torch.float32)
```

```text
训练序列数：38
```

```python
class GRU(nn.Module):
    # 包含PyTorch的GRU和拼接的MLP
    def __init__(self, input_size, output_size, hidden_size):
        super().__init__()
        # GRU模块
        self.gru = nn.GRU(input_size=input_size, hidden_size=hidden_size) 
        # 将中间变量映射到预测输出的MLP
        self.linear = nn.Linear(hidden_size, output_size)
        
    def forward(self, x, hidden):
        # 前向传播
        # x的维度为(batch_size, seq_len, input_size)
        # GRU模块接受的输入为(seq_len, batch_size, input_size)
        # 因此需要对x进行变换
        # transpose函数可以交换x的坐标轴
        # out的维度是(seq_len, batch_size, hidden_size)
        out, hidden = self.gru(torch.transpose(x, 0, 1), hidden) 
        # 取序列最后的中间变量输入给全连接层
        out = self.linear(out.view(-1, hidden_size))
        return out, hidden
```

```python
# 超参数
input_size = 1 # 输入维度
output_size = 1 # 输出维度
hidden_size = 16 # 中间变量维度
learning_rate = 5e-4

# 初始化网络
gru = GRU(input_size, output_size, hidden_size)
gru_optim = torch.optim.Adam(gru.parameters(), lr=learning_rate)

# GRU测试函数，x和hidden分别是初始的输入和中间变量
def test_gru(gru, x, hidden, pred_steps):
    pred = []
    inp = x.view(-1, input_size)
    for i in range(pred_steps):
        gru_pred, hidden = gru(inp, hidden)
        pred.append(gru_pred.detach())
        inp = gru_pred
    return torch.concat(pred).reshape(-1)
```

```python
# MLP的超参数
hidden_1 = 32
hidden_2 = 16
mlp = nn.Sequential(
    nn.Linear(input_size, hidden_1),
    nn.ReLU(),
    nn.Linear(hidden_1, hidden_2),
    nn.ReLU(),
    nn.Linear(hidden_2, output_size)
)
mlp_optim = torch.optim.Adam(mlp.parameters(), lr=learning_rate)

# MLP测试函数，相比于GRU少了中间变量
def test_mlp(mlp, x, pred_steps):
    pred = []
    inp = x.view(-1, input_size)
    for i in range(pred_steps):
        mlp_pred = mlp(inp)
        pred.append(mlp_pred.detach())
        inp = mlp_pred
    return torch.concat(pred).reshape(-1)
```

```python
max_epoch = 150
criterion = nn.functional.mse_loss
hidden = None # GRU的中间变量

# 训练损失
gru_losses = []
mlp_losses = []
gru_test_losses = []
mlp_test_losses = []
# 开始训练
with tqdm(range(max_epoch)) as pbar:
    for epoch in pbar:
        st = 0
        gru_loss = 0.0
        mlp_loss = 0.0
        # 随机梯度下降
        for X, y in zip(x_train, y_train):
            # 更新GRU模型
            # 我们不需要通过梯度回传更新中间变量
            # 因此将其从有梯度的部分分离出来
            if hidden is not None:
                hidden.detach_()
            gru_pred, hidden = gru(X[None, ...], hidden)
            gru_train_loss = criterion(gru_pred.view(y.shape), y)
            gru_optim.zero_grad()
            gru_train_loss.backward()
            gru_optim.step()
            gru_loss += gru_train_loss.item()
            # 更新MLP模型
            # 需要对输入的维度进行调整，变成(seq_len, input_size)的形式
            mlp_pred = mlp(X.view(-1, input_size))
            mlp_train_loss = criterion(mlp_pred.view(y.shape), y)
            mlp_optim.zero_grad()
            mlp_train_loss.backward()
            mlp_optim.step()
            mlp_loss += mlp_train_loss.item()
        
        gru_loss /= len(x_train)
        mlp_loss /= len(x_train)
        gru_losses.append(gru_loss)
        mlp_losses.append(mlp_loss)
        
        # 训练和测试时的中间变量序列长度不同，训练时为seq_len，测试时为1
        gru_pred = test_gru(gru, x_test[0], hidden[:, -1], len(y_test))
        mlp_pred = test_mlp(mlp, x_test[0], len(y_test))
        gru_test_loss = criterion(gru_pred, y_test).item()
        mlp_test_loss = criterion(mlp_pred, y_test).item()
        gru_test_losses.append(gru_test_loss)
        mlp_test_losses.append(mlp_test_loss)
        
        pbar.set_postfix({
            'Epoch': epoch,
            'GRU loss': f'{gru_loss:.4f}',
            'MLP loss': f'{mlp_loss:.4f}',
            'GRU test loss': f'{gru_test_loss:.4f}',
            'MLP test loss': f'{mlp_test_loss:.4f}'
        })
```

```python
# 最终测试结果
gru_preds = test_gru(gru, x_test[0], hidden[:, -1], len(y_test)).numpy()
mlp_preds = test_mlp(mlp, x_test[0], len(y_test)).numpy()

plt.figure(figsize=(13, 5))

# 绘制训练曲线
plt.subplot(121)
x_plot = np.arange(len(gru_losses)) + 1
plt.plot(x_plot, gru_losses, color='blue', 
    label='GRU training loss')
plt.plot(x_plot, mlp_losses, color='red', 
    ls='-.', label='MLP training loss')
plt.plot(x_plot, gru_test_losses, color='blue', 
    ls='--', label='GRU test loss')
plt.plot(x_plot, mlp_test_losses, color='red', 
    ls=':', label='MLP test loss')
plt.xlabel('Training step')
plt.ylabel('Loss')
plt.legend(loc='lower left')

# 绘制真实数据与模型预测值的图像
plt.subplot(122)
plt.scatter(np.arange(split), data[:split], color='blue', 
    s=10, label='training set')
plt.scatter(np.arange(split, num_data), data[split:], color='none', 
    edgecolor='orange', s=10, label='test set')
plt.scatter(np.arange(split, num_data - 1), mlp_preds, color='violet', 
    marker='x', alpha=0.4, s=20, label='MLP preds')
plt.scatter(np.arange(split, num_data - 1), gru_preds, color='green', 
    marker='*', alpha=0.4, s=20, label='GRU preds')
plt.legend(loc='lower left')
plt.savefig('output_20_0.png')
plt.savefig('output_20_0.pdf')
plt.show()
```

<!-- course-full-migration:hands-on-ml:end -->

## 推荐学习资源

- [动手学深度学习：循环神经网络章节（在线版）](https://zh.d2l.ai/chapter_recurrent-neural-networks/)
- [《Deep Learning》第10章 序列建模](https://www.deeplearningbook.org/contents/rnn.html)
- [LSTM 论文 (arXiv:1303.4503)](https://arxiv.org/abs/1303.4503)
- [GRU 论文 (arXiv:1409.1259)](https://arxiv.org/abs/1409.1259)

## 关联技能点

→ `dl-cnn`、`transformer`、`pt-autograd`、`norm`
