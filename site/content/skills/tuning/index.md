+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "训练调参与诊断"
skill_id = "tuning"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "训练调参与诊断：loss 曲线分析、过拟合/欠拟合、梯度异常与学习率策略。"
math = true
+++

# 训练调参与诊断

> **等级**：进阶 ｜ **子领域**：工程优化 ｜ **技能 ID**：`tuning`

## 技能概述

调参不是盲目试学习率，而是根据 loss 曲线、训练/验证差距、梯度范数和任务指标定位问题。过拟合、欠拟合、梯度爆炸、学习率过大/过小、数据分布漂移和正则不足在曲线上有不同症状。系统化诊断能把"玄学调参"变成可复现实验。

主线：**建立基线 → 看曲线 → 定位病因 → 单变量调整 → 对照验证**。

```mermaid
flowchart TD
    A[训练日志与曲线] --> B[症状分类]
    B -->|训练 loss 高且验证高| C[欠拟合: 容量/数据/lr]
    B -->|训练低验证高| D[过拟合: 正则/数据/早停]
    B -->|loss 震荡/爆炸| E[学习率/梯度/数值精度]
    B -->|指标与 loss 不一致| F[评估或标签问题]
    C --> G[单变量实验]
    D --> G
    E --> G
    F --> G
    G --> H[对照验证与记录]
```

## 核心机制

### 1. 曲线症状

| 症状 | 常见原因 | 处理 |
|---|---|---|
| 训练 loss 不降 | lr 太小、数据错误、模型容量不足 | 检查数据、提高 lr、增大模型 |
| 训练 loss 低验证高 | 过拟合、分布差异 | 正则、数据增强、早停 |
| loss 震荡 | lr 过大、batch 太小 | 降 lr、增大 batch、warmup |
| loss spike | 脏 batch、梯度爆炸 | 裁剪、回滚、数据过滤 |
| 指标不随 loss 改善 | 标签/评估错配 | 检查指标定义和验证集 |

### 2. 学习率策略

- Warmup：避免初期大梯度破坏随机初始化。
- Cosine / Step decay：后期降低学习率稳定收敛。
- 分层学习率：预训练层小 lr，新头大 lr。
- 自适应优化器：AdamW 参数 $\beta_2$、weight decay 与 eps 都影响稳定性。

### 3. 正则与数据

- Weight decay、dropout、label smoothing。
- 数据增强与噪声注入。
- Mixup/CutMix 改善泛化边界。
- 早停选择最佳验证 checkpoint。
- 类别重采样或加权处理分布偏差。

### 4. 实验纪律

一次只改一个变量，固定随机种子，记录数据版本、超参、代码 commit 和指标。没有对照的"经验调参"无法积累。

## 代码骨架：诊断摘要

```python
def diagnose(history):
    train_gap = history["train_loss"][-1] - history["train_loss"][0]
    gen_gap = history["val_loss"][-1] - history["train_loss"][-1]
    grad_p99 = np.percentile(history["grad_norm"], 99)

    if grad_p99 > 100:
        return "gradient_risk"
    if gen_gap > 0.3:
        return "overfitting"
    if train_gap > -0.05:
        return "underfitting"
    return "healthy"
```

工程要点：
- 先看验证集是否可信，再解读曲线。
- 用学习率 range test 找合理量级。
- 对长训练保存 best/last 两套 checkpoint。
- 记录失败实验，避免重复踩坑。

## 对比表

| 诊断信号 | 指向 | 验证方法 |
|---|---|---|
| 训练/验证 gap 大 | 过拟合 | 增大正则或数据 |
| 两边 loss 都高 | 欠拟合 | 增大容量/训练更久 |
| grad norm 高 | 不稳定 | 裁剪/降 lr |
| val 指标抖动 | batch 小/验证集小 | 增大验证集/EMA |

## 面试追问链

- **Q：loss 下降但准确率不变？** → 可能标签噪声、类别不平衡、评估阈值不当或模型输出校准差。
- **Q：什么时候用 warmup？** → 大模型、强增强、自适应优化器初期梯度不稳时。
- **Q：如何判断是否过拟合？** → 训练指标持续变好而验证指标停滞或变差。
- **Q：weight decay 和 dropout 如何选？** → 先看数据规模和模型容量，用验证曲线做单变量对照。
- **Q：学习率太大有什么表现？** → loss 震荡、NaN、验证指标突然退化。
- **Q：为什么要固定随机种子？** → 排除随机性干扰，保证调参结论可靠。

## 推荐学习资源

- [Deep Learning Book](https://www.deeplearningbook.org/)
- [Stanford CS231n 课程笔记](https://cs231n.github.io/)
- [AdamW 论文 (arXiv:1711.05101)](https://arxiv.org/abs/1711.05101)
- [Practical Recommendations for Gradient-Based Training of Deep Architectures](https://arxiv.org/abs/1206.5533)

## 关联技能点

→ `dl-opt`、`init`、`norm`、`pt-amp`、`train-stability`、`eval-ml`、`metrics`、`mu-param`、`data-quality`
