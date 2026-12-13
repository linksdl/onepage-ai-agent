+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "半监督学习"
skill_id = "semi-sup"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "半监督学习：伪标签、FixMatch 强弱增强一致性、Mean Teacher 与确认偏差控制。"
math = true
+++

# 半监督学习

> **等级**：进阶 ｜ **子领域**：机器学习 ｜ **技能 ID**：`semi-sup`

## 技能概述

半监督学习利用大量无标注样本提升模型泛化：小部分有标签数据提供监督信号，无标签数据通过伪标签或一致性约束参与训练。Pseudo-Labeling 用模型预测作为软/硬标签，FixMatch 要求弱增强与强增强视图预测一致，Mean Teacher 用 EMA 教师提供稳定目标。核心风险是确认偏差：错误伪标签被模型自己强化。

主线：**少量标注 → 教师预测 → 置信筛选 → 一致性训练 → 偏差校正**。

```mermaid
flowchart TD
    A[少量有标签数据] --> B[监督训练]
    B --> C[教师模型]
    D[大量无标签数据] --> E[弱增强/强增强]
    E --> C
    C --> F{高置信伪标签?}
    F -->|是| G[用伪标签监督强增强视图]
    F -->|否| H[丢弃或降权]
    G --> I[学生模型更新]
    I --> J[EMA 更新教师]
    J --> C
```

## 核心机制

### 1. Pseudo-Labeling

对无标签样本 $x_u$，模型预测 $p_\theta(y|x_u)$，取硬标签：
$$
\hat y=\arg\max_y p_\theta(y|x_u)
$$

训练损失：
$$
\mathcal{L}_{u}=-\mathbf{1}[\max p_\theta>\tau]\log p_\theta(\hat y|x_u)
$$

置信阈值 $\tau$ 控制伪标签数量与质量。阈值过低会引入噪声，过高则利用不足。

### 2. FixMatch

FixMatch 用弱增强生成伪标签，用强增强视图计算损失：
$$
\mathcal{L}_{u}=\mathbf{1}[\max p_\theta(y|\alpha_w(x_u))>\tau]
\,\mathrm{CE}\big(\hat y, p_\theta(y|\alpha_s(x_u))\big)
$$

弱增强通常是翻转/平移，强增强是 RandAugment、CutMix 或颜色扰动。一致性思想：语义不因增强而改变。

### 3. Mean Teacher

教师参数是学生参数的指数移动平均：
$$
\theta'_t=\lambda\theta'_{t-1}+(1-\lambda)\theta_t
$$

教师输出更稳定，减少学生自训练造成的震荡。常结合一致性损失：
$$
\mathcal{L}_{\mathrm{cons}}=\|p_{\theta'}(x)-p_\theta(x)\|^2
$$

### 4. 确认偏差

模型早期错误会变成高置信伪标签，进一步固化错误。缓解方法：
- 置信阈值随时间升高或按类别校准。
- 类别分布均衡，避免多数类支配。
- 对伪标签做 soft label 或温度校准。
- 使用强增强与多视图一致性。
- 保留有标签验证集监控真实性能。

## 代码骨架

```python
def fixmatch_loss(model, x_l, y_l, x_u, tau=0.95):
    sup = cross_entropy(model(x_l), y_l)

    with torch.no_grad():
        prob_w = model(weak_aug(x_u)).softmax(dim=1)
        conf, pseudo = prob_w.max(dim=1)
        mask = conf > tau

    logits_s = model(strong_aug(x_u[mask]))
    unsup = cross_entropy(logits_s, pseudo[mask])
    return sup + lambda_u * unsup
```

工程要点：
- 有标签/无标签 batch 比例要稳定。
- BatchNorm 在小 batch 下可用 GN/LN 替代。
- 类别先验严重偏移时要做 distribution alignment。
- 验证集必须只用真实标签，不参与伪标签生成。

## 对比表

| 方法 | 核心信号 | 优点 | 风险 |
|---|---|---|---|
| Pseudo-Labeling | 高置信预测 | 简单 | 确认偏差 |
| FixMatch | 弱/强增强一致性 | 强基线 | 增强策略敏感 |
| Mean Teacher | EMA 教师一致性 | 稳定 | 训练记忆开销 |
| VAT | 对抗扰动一致性 | 无需强增强 | 计算较重 |
| Co-Training | 多视图互教 | 可利用多模态 | 视图需条件独立 |

## 面试追问链

- **Q：半监督和监督学习的本质区别？** → 半监督把无标签数据的分布信息或一致性约束引入训练目标。
- **Q：FixMatch 为什么要弱增强生成伪标签？** → 弱增强保留语义，强增强提供一致性压力。
- **Q：置信阈值越高越好吗？** → 不是，阈值越高伪标签越准但数据利用越少，需要按类别校准。
- **Q：Mean Teacher 为什么更稳定？** → EMA 平滑了学生参数更新噪声。
- **Q：如何判断确认偏差？** → 看伪标签类别分布是否越来越极端、验证集性能是否下降。
- **Q：半监督与自训练的区别？** → 自训练是迭代伪标签特例，现代半监督更强调一致性正则和系统化筛选。

## 推荐学习资源

- [FixMatch: Simplifying Semi-Supervised Learning with Consistency and Confidence](https://arxiv.org/abs/2001.07685)
- [Mean Teachers are Better Role Models](https://arxiv.org/abs/1703.01780)
- [Pseudo-Label: The Simple and Efficient Semi-Supervised Learning Method](https://www.cs.cmu.edu/~kuznetsov/semi_supervised/)
- [Stanford CS229 机器学习课程](https://cs229.stanford.edu/)

## 关联技能点

→ `data-quality`、`data-aug`、`metrics`、`eval-ml`、`train-stability`、`pt-data`

