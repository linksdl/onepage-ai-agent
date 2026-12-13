+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "元学习"
skill_id = "meta-learn"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "元学习：MAML 与梯度型元学习、少样本学习、原型网络与度量学习、学习如何学习，含 MAML 推导、对比表、代码与面试追问链。"
math = true
+++

# 元学习

> **等级**：高阶 ｜ **子领域**：机器学习 ｜ **技能 ID**：`meta-learn`

## 技能概述

元学习（Meta-Learning）的目标是"学会如何学习"——让模型在大量小任务上训练，获得一种快速适应新任务的能力，面对只有几个样本的新任务时能迅速调整。它和传统机器学习的区别：传统方法在单一大任务上从零训练，元学习跨任务训练出"先验"，用少量梯度步就能适配。核心方法分三派：**梯度型（MAML）**、**度量型（原型网络/Siamese）**、**记忆型（Meta-RNN）**。

```mermaid
flowchart TD
    A[任务分布 p(T)] --> B[元训练: 采样多个小任务]
    B --> C{方法流派}
    C -->|梯度型| D[MAML: 学一个好的初始化]
    C -->|度量型| E[原型网络: 学一个度量空间]
    C -->|记忆型| F[Meta-RNN: 学一个更新规则]
    D & E & F --> G[元测试: 新任务仅少量样本]
    G --> H[快速适应: 几步梯度/近邻比较]
```

## MAML：梯度型元学习

MAML（Model-Agnostic Meta-Learning）学的是一个对任务变化敏感的初始化参数 $\theta$，使得从它出发用少量样本做一两步梯度下降就能适配新任务：

$$
\theta' = \theta - \alpha \nabla_\theta \mathcal{L}_{\mathcal{T}_i}(f_\theta)
$$

元目标是最小化适配后损失之和：
$$
\min_\theta \sum_{\mathcal{T}_i}\mathcal{L}_{\mathcal{T}_i}(f_{\theta_i'}),\quad \theta_i'=\theta-\alpha\nabla_\theta\mathcal{L}_{\mathcal{T}_i}(f_\theta)
$$

关键是对 $\theta$ 求二阶梯度（梯度通过梯度），这就是 MAML 计算昂贵的来源；FOMAML/Reptile 用一阶近似降低开销。

## 方法流派对比

| 流派 | 代表 | 核心思想 | 优点 | 缺点 |
|---|---|---|---|---|
| 梯度型 | MAML/Reptile | 学初始化，微调几步 | 通用、可与任意模型结合 | 二阶梯度贵、训练不稳 |
| 度量型 | 原型网络/Siamese/匹配网络 | 学度量空间，近邻分类 | 快、无需微调 | 依赖任务相似性 |
| 记忆型 | Meta-RNN/MAML++ | 学更新规则 | 表达力强 | 复杂、难训练 |

## 少样本学习（Few-shot）

N-way K-shot 是标准设定：每个任务 N 个类、每类 K 个标注样本。原型网络把每类样本均值作为"原型"，新样本按到原型的距离分类：
$$
c_k=\frac{1}{|S_k|}\sum_{(x_i,y_i)\in S_k} f_\theta(x_i),\quad \hat y=\arg\max_k -d(f_\theta(x),c_k)
$$

## 代码：MAML 内循环骨架

```python
def maml_step(model, tasks, inner_lr=0.01, meta_lr=1e-3):
    meta_grads = []
    for task in tasks:                        # 采样一批任务
        x_s, y_s = task.support              # 支持集
        x_q, y_q = task.query                # 查询集
        fast_weights = {k: v.clone() for k, v in model.named_parameters()}
        # 内循环：在支持集上走一步
        loss_s = ce(model.forward(x_s, fast_weights), y_s)
        grads = torch.autograd.grad(loss_s, fast_weights.values(), create_graph=True)
        fast_weights = {k: w - inner_lr * g
                        for (k, w), g in zip(fast_weights.items(), grads)}
        # 外循环：查询集损失对原始参数求梯度
        loss_q = ce(model.forward(x_q, fast_weights), y_q)
        meta_grads.append(torch.autograd.grad(loss_q, model.parameters()))
    # 汇总所有任务的元梯度并更新
    for p, g in zip(model.parameters(), zip(*meta_grads)):
        p.data -= meta_lr * sum(gi for gi in g) / len(g)
```

## 面试追问链

- **Q：元学习和普通迁移学习的区别？** → 迁移学习把大数据集学到的特征迁移到小任务；元学习跨大量小任务学"如何快速学"的能力（初始化/度量/更新规则）。
- **Q：MAML 为什么要二阶梯度？** → 元目标是"适配后损失"，适配本身是梯度下降，对初始参数求导需穿过这一步梯度，因此是梯度 through 梯度。
- **Q：MAML 和预训练微调的区别？** → 预训练优化在单一大数据集上的性能；MAML 优化"微调后的性能"，显式为快速适配而训练。
- **Q：原型网络为什么适合少样本？** → 它学一个度量空间，新类只要有少量样本算原型即可分类，无需逐任务优化参数。
- **Q：FOMAML/Reptile 做了什么简化？** → 忽略二阶项，用一阶近似或参数直接向任务适配方向移动，大幅降低计算与内存开销。

## 推荐学习资源

- [MAML: Model-Agnostic Meta-Learning (arXiv:1703.03400)](https://arxiv.org/abs/1703.03400)
- [Prototypical Networks (arXiv:1703.05175)](https://arxiv.org/abs/1703.05175)
- [Reptile: a Scalable Metalearning Algorithm](https://arxiv.org/abs/1803.02999)

## 关联技能点

→ `rl-mdp`（任务分布视角）、`sft-data`（数据构造）、`prompt-eng`（上下文学习对照）、`llm`（预训练初始化对照）、`distribution-shift`（分布偏移与域适应）
