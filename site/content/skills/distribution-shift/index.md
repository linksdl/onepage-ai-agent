+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "分布偏移与域适应"
skill_id = "distribution-shift"
level = "基础"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "分布偏移与域适应：协变量偏移/标签偏移/概念偏移三类诊断、经验风险 vs 真实风险、重要性加权（协变量纠正的对数几率回归、标签纠正的混淆矩阵）、批量/在线学习/老虎机/控制/RL 问题分类法，以及反馈循环与公平性。以动手学深度学习「环境和分布偏移」章节为主体，含公式、图与面试追问链。"
math = true
+++

# 分布偏移与域适应

> **等级**：基础 ｜ **子领域**：机器学习 ｜ **技能 ID**：`distribution-shift`

## 技能概述

机器学习默认训练数据和测试数据**同分布**（i.i.d.），但真实部署中这个假设常常崩塌：训练集是真实照片、线上全是卡通图；用大学生血样当健康对照去测老年男性疾病；模型上线后再也不更新——这些都是**分布偏移（distribution shift）**。本技能讲三件事：如何**区分**三类偏移、如何在有假设时**数学纠正**、以及理解**在线/强化学习**为什么是另一种问题设定。这是算法岗高频面试点，也是模型上线翻车的最常见根因。

```mermaid
flowchart TD
    A[分布偏移<br/>P_train ≠ P_test] --> B[协变量偏移<br/>P(x) 变, P(y\|x) 不变]
    A --> C[标签偏移<br/>P(y) 变, P(x\|y) 不变]
    A --> D[概念偏移<br/>标签定义本身变了]
    B --> B1[重要性加权 β=p(x)/q(x)<br/>判别器估计密度比]
    C --> C1[标签似然比 β=p(y)/q(y)<br/>混淆矩阵估计]
    D --> D1[只能重新标注<br/>或缓慢更新]
    E[反馈循环<br/>预测改变环境] --> A
```

## 三类偏移（文档主体）

设源分布 $q$（训练）、目标分布 $p$（测试）。

| 类型 | 什么在变 | 什么不变 | 合理假设场景 | 典型例子 |
|---|---|---|---|---|
| **协变量偏移** covariate shift | 输入 $p(\mathbf{x})$ | 条件 $P(y\mid \mathbf{x})$ | $\mathbf{x}\to y$（因→果） | 真实照片训练、卡通图测试 |
| **标签偏移** label shift | 标签边缘 $P(y)$ | 类条件 $P(\mathbf{x}\mid y)$ | $y\to\mathbf{x}$（果←因） | 疾病流行率变化，症状→疾病 |
| **概念偏移** concept shift | 标签的**定义** | — | 语义随时间/地点演化 | "软饮"叫法因地区而异、时髦词、职称 |

**关键判别口诀**：纠结"是 x 变还是 y 变"时看因果方向——若认为特征导致标签（x→y），用协变量偏移假设；若认为标签导致特征（y→x，如疾病引起症状），用标签偏移假设。概念偏移最棘手：猫还是猫，但"白/黑动物"这类标签语义变了，**没有原则性解法，只能重新收集标签**。

**非平稳分布**：分布缓慢变化且模型不更新（2009 年训练的广告模型不认识 iPad；圣诞过后还推荐圣诞帽）。这与突发偏移相对，靠持续用新数据更新权重来适应。

## 经验风险 vs 真实风险

训练时最小化的是**经验风险**——训练样本上的平均损失：

$$\mathop{\mathrm{minimize}}_f \frac{1}{n}\sum_{i=1}^n l(f(\mathbf{x}_i), y_i)$$

我们真正关心的是**真实风险**——从真实分布 $p(\mathbf{x},y)$ 采样的一切数据的期望损失：

$$E_{p(\mathbf{x},y)}[l(f(\mathbf{x}), y)] = \iint l(f(\mathbf{x}),y)\, p(\mathbf{x},y)\, d\mathbf{x}\,dy$$

经验风险最小化（ERM）是用前者近似后者的实用策略。**分布偏移会打破这个近似的成立前提**，所以测试时不考虑偏移就会掉点。

## 协变量偏移纠正（重要性加权）

条件分布不变 $p(y\mid\mathbf{x})=q(y\mid\mathbf{x})$，但样本来自错的源分布 $q(\mathbf{x})$。用恒等式改写真实风险：

$$\iint l(f(\mathbf{x}),y)\,p(y\mid\mathbf{x})p(\mathbf{x}) = \iint l(f(\mathbf{x}),y)\,q(y\mid\mathbf{x})q(\mathbf{x})\underbrace{\frac{p(\mathbf{x})}{q(\mathbf{x})}}_{\beta_i}$$

于是用**加权经验风险**训练即可，权重 $\beta_i = p(\mathbf{x}_i)/q(\mathbf{x}_i)$ 是密度比。密度比怎么估？训练一个**二元分类器**区分"目标样本 $p$（标 +1）"和"源样本 $q$（标 −1）"，用对数几率回归 $P(z=1\mid\mathbf{x})=1/(1+e^{-h(\mathbf{x})})$，则

$$\frac{P(z=1\mid\mathbf{x})}{P(z=-1\mid\mathbf{x})} = \frac{p(\mathbf{x})}{q(\mathbf{x})} \quad\Rightarrow\quad \beta_i = \exp(h(\mathbf{x}_i))$$

实操中 clamp 到 $\min(\exp(h(\mathbf{x}_i)), c)$ 防止个别权重爆炸。**关键优势：只需要目标域的无标签特征** $\mathbf{x}\sim p$，不需要目标标签。前提是目标样本在训练分布中出现概率非零，否则 $\beta$ 无穷大。

## 标签偏移纠正（混淆矩阵）

标签变、类条件不变 $p(\mathbf{x}\mid y)=q(\mathbf{x}\mid y)$，权重变成**标签似然比** $\beta_i = p(y_i)/q(y_i)$。好处是标签通常低维（图像是高维），估计更容易。用源域上训练好的分类器在验证集上算**混淆矩阵** $\mathbf{C}$（列=真实类 $j$，行=预测类 $i$，$c_{ij}$ 为比例），再取测试集上的平均模型输出 $\mu(\hat{\mathbf{y}})$，解线性系统：

$$\mathbf{C}\,p(\mathbf{y}) = \mu(\hat{\mathbf{y}}) \quad\Rightarrow\quad p(\mathbf{y}) = \mathbf{C}^{-1}\mu(\hat{\mathbf{y}})$$

分类器足够准、且目标只含见过的类别时，$\mathbf{C}$ 可逆，即可得到目标标签分布，进而加权纠正。概念偏移无法如此纠正——缓慢变化时用新数据更新现有网络权重，突变时只能重采标注。

## 学习问题的分类法（文档后半）

| 设定 | 特点 | 例子 |
|---|---|---|
| **批量学习** | 一次性训练，部署后不再更新 | 猫门视觉系统装到用户家 |
| **在线学习** | 观测 x → 预测 → 观测 y → 损失 → 更新模型，逐样本循环 | 预测明日股价并交易 |
| **老虎机** bandits | 动作集合有限（离散手臂），有更强最优性保证 | 推荐系统选哪个广告位 |
| **控制** | 环境**记住**你做过什么，响应依赖历史 | PID 控制器、新闻推荐、超参自调整 |
| **强化学习** | 基于环境行动以最大化预期收益 | 棋类、自动驾驶控制器 |

静止环境里有效的策略，在环境会改变时未必有效；环境变化的速度和方式决定该选哪类算法。

## 反馈循环与公平性

**失控反馈循环**：预测性警务把巡逻往"预测高危"社区倾斜 → 巡逻多则发现犯罪多 → 数据 feeding 回模型 → 预测更高 → 更多巡逻。模型预测与训练数据耦合，偏差被自我强化。部署决策系统时精度往往不是合适指标，需考虑**错误成本的敏感性**（错分到某类可能是歧视、到另一类无害），并监控模型与环境的意外纠缠。

## 代码：协变量偏移检测器

```python
import torch
from torch import nn

def estimate_weight_ratio(X_src, X_tgt, hidden=64):
    """训练判别器区分源/目标域，beta = exp(h(x)) 估计密度比 p(x)/q(x)。"""
    X = torch.cat([X_src, X_tgt])
    y = torch.cat([torch.zeros(len(X_src)), torch.ones(len(X_tgt))])  # 目标=1
    clf = nn.Sequential(nn.Linear(X.shape[1], hidden), nn.ReLU(),
                        nn.Linear(hidden, 1))  # 输出 logit h(x)
    opt = torch.optim.Adam(clf.parameters(), lr=1e-3)
    for _ in range(500):
        logit = clf(X).squeeze()
        loss = nn.functional.binary_cross_entropy_with_logits(logit, y)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        beta = torch.exp(clf(X_src).squeeze()).clamp(max=10.0)  # clamp 防爆
    return beta  # 用于加权经验风险：sum(beta_i * loss_i)
```

## 面试追问链

- **Q：什么是分布偏移？有哪三类？** → 训练/测试不同分布；协变量（x 变、条件不变）、标签（y 边缘变、类条件不变）、概念（标签定义变）。
- **Q：协变量偏移和标签偏移怎么区分？** → 看因果方向：x→y 用协变量假设，y→x 用标签假设；两者都可能成立时优先标签偏移（低维更好估）。
- **Q：怎么检测协变量偏移？** → 训练二分类器区分源域/目标域样本，能分辨说明存在偏移（文档练习 2）。
- **Q：协变量偏移怎么纠正？为什么只要目标无标签数据？** → 重要性加权 $\beta=p(x)/q(x)$；密度比用判别器的 exp(logit) 估计，判别器只需要两边的特征 x，不需要目标标签。
- **Q：标签偏移的权重是什么？怎么估目标标签分布？** → $p(y)/q(y)$；解 $\mathbf{C}p(\mathbf{y})=\mu(\hat{\mathbf{y}})$，用混淆矩阵逆乘平均预测。
- **Q：概念偏移能纠正吗？** → 原则上不能（标签语义变了），缓慢变化用新数据更新权重，突变只能重新标注。
- **Q：经验风险和真实风险的区别？** → 前者是训练集平均损失，后者是真实分布的期望损失；ERM 用前者近似后者，分布偏移会破坏近似。
- **Q：在线学习与批量学习的本质区别？** → 在线是"观测 x→预测→观测 y→更新"的逐样本闭环，模型随数据流持续改进；批量是一次性训练后固定。
- **Q：什么是失控反馈循环？** → 模型预测改变环境、环境又反哺训练数据，偏差自我放大（预测性警务）；需监控并谨慎设计决策系统。

## 推荐学习资源

- [动手学深度学习：环境和分布偏移（在线版）](https://zh.d2l.ai/chapter_multilayer-perceptrons/environment.html)
- [Covariate Shift 纠正经典论文 (NeurIPS 2016)](https://papers.nips.cc/paper/2016/hash/a3048f95a90ead431bA4233e5fec1e18-Abstract.html)
- [Domain Adaptation 综述 (JMLR)](https://jmlr.org/papers/v12/pan10a.html)

## 关联技能点

→ `ml-linear`、`ml-svm`、`ml-tree`、`ml-cluster`、`metrics`
