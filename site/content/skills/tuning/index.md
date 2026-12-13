+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "训练调参与稳定性诊断"
skill_id = "tuning"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 20:02"
version = 3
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

→ `dl-opt`、`init`、`norm`、`pt-amp`、`tuning`、`eval-ml`

<!-- audit-merge:train-stability -->

## 训练稳定性

## 技能概述

大规模预训练中一次 loss spike 就可能毁掉数小时算力。训练稳定性通过监控梯度范数、激活尺度、注意力 logits、损失趋势和数据批次质量，结合梯度裁剪、归一化、优化器参数调整与自动回滚来防事故。核心思想是：先让训练不炸，再追求极致收敛速度。

主线：**指标监控 → 异常检测 → 稳定化手段 → 检查点回滚 → 根因复盘**。

```mermaid
flowchart TD
    A[训练 step] --> B[监控 loss/grad/activation/lr]
    B --> C{异常检测}
    C -->|loss spike| D[暂停并记录 batch]
    C -->|grad norm 过大| E[梯度裁剪]
    C -->|attn logits 爆炸| F[QK-Norm/QK-Clip]
    D --> G[自动回滚最近 checkpoint]
    E --> A
    F --> A
    G --> H[降低 lr / 调整数据 / 重跑]
    H --> A
```

## 核心机制

### 1. 常见异常

- Loss spike：损失突然升高。
- 梯度爆炸：grad norm 急剧增大。
- 激活溢出：AMP 下出现 inf/NaN。
- 注意力 logits 过大：softmax 饱和，梯度消失。
- 数据异常：脏样本、重复极高、格式突变。
- 学习率/调度错误：warmup 不足或 restart 过猛。

### 2. 稳定化手段

- 梯度裁剪：`clip_grad_norm_` 限制全局梯度范数。
- 归一化：Pre-LN、RMSNorm 保持激活尺度。
- QK-Norm / QK-Clip：约束 query/key 幅度，防止 attention logits 爆炸。
- 优化器：Adam $\beta_2=0.95$ 在大模型训练中常用，降低二阶矩惯性。
- 初始化：按宽度和激活尺度设置方差，必要时用 μP。
- 混合精度：BF16 比 FP16 更稳；FP16 需 loss scaling。
- 数据清洗：去重、过滤极端长度、异常 token 比例。

### 3. 自动回滚

训练系统应保存周期性 checkpoint 与 step-level metric。检测到 spike：
1. 立即暂停，不继续污染后续权重。
2. 保存异常 batch 与上下文。
3. 回滚到最近健康 checkpoint。
4. 跳过问题 batch 或降低学习率重跑。
5. 记录事故供复盘。

## 代码骨架

```python
def train_step_safe(model, batch, optimizer, scaler, max_grad_norm=1.0):
    optimizer.zero_grad(set_to_none=True)
    loss = forward_loss(model, batch)

    if not torch.isfinite(loss):
        raise NonFiniteLoss(batch.id)

    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

    if not torch.isfinite(grad_norm):
        raise NonFiniteGradient(batch.id)

    scaler.step(optimizer)
    scaler.update()
    return loss.item(), grad_norm.item()
```

工程要点：
- 监控 p99 grad norm，而不只看平均值。
- 记录 batch id 与数据源，便于定位脏数据。
- 不要把 spike 简单归咎于"数据差"，先检查 lr/scheduler/数值精度。
- 自动回滚要有明确阈值和人工告警。

## 对比表

| 手段 | 针对问题 | 代价 |
|---|---|---|
| 梯度裁剪 | 梯度爆炸 | 可能减慢收敛 |
| Pre-LN/RMSNorm | 激活尺度漂移 | 结构约束 |
| QK-Norm/Clip | attention logits 爆炸 | 轻微改动注意力 |
| BF16 + loss scaling | 半精度溢出 | 硬件/精度权衡 |
| 自动回滚 | 不可逆污染 | 丢失部分进度 |
| 数据过滤 | 脏样本 | 可能减少覆盖 |

## 面试追问链

- **Q：loss spike 首先查什么？** → 梯度范数、学习率调度、AMP 溢出、异常 batch 和 attention logits。
- **Q：梯度裁剪为什么有用？** → 限制单步参数更新幅度，避免异常 batch 把优化器状态带偏。
- **Q：QK-Norm 解决什么？** → 约束 q/k 的尺度，避免点积过大导致 softmax 饱和。
- **Q：为什么常用 BF16？** → 动态范围更大，训练中比 FP16 更不容易溢出。
- **Q：Adam β2 调低有什么影响？** → 二阶矩估计更快适应梯度变化，可能提升稳定性但增加噪声。
- **Q：为什么需要自动回滚？** → 一次 NaN 或 spike 可能污染 Adam 状态，继续训练难以恢复。

## 推荐学习资源

- [DeepSeek-V3 技术报告](https://arxiv.org/abs/2412.19437)
- [On the Stability of Language Model Training 相关研究](https://arxiv.org/abs/2304.07754)
- [Megatron-LM 文档](https://github.com/NVIDIA/Megatron-LM)
- [Mixed Precision Training 论文 (arXiv:1710.03740)](https://arxiv.org/abs/1710.03740)

## 关联技能点

→ `norm`、`init`、`dl-opt`、`pt-amp`、`mu-param`、`tuning`
