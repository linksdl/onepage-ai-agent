+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "评估指标体系"
skill_id = "metrics"
level = "入门"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "评估指标体系：分类指标（准确率/精确率/召回率/F1/ROC-AUC/PR-AUC）、回归指标（MSE/MAE/R²）、检测分割指标（IoU/mAP）、语言模型指标（困惑度/BLEU），以及类别不平衡下的指标选择与陷阱。"
math = true
+++

# 评估指标体系

> **等级**：入门 ｜ **子领域**：机器学习 ｜ **技能 ID**：`metrics`

## 技能概述

"模型好不好"必须用指标量化，而**选错指标比选错模型更危险**——尤其在类别不平衡时，准确率可以高达 99% 却毫无用处。本篇按任务类型梳理常用指标：分类（Precision/Recall/F1/AUC）、回归（MSE/MAE/R²）、检测分割（IoU/mAP）、语言模型（困惑度/BLEU），并点明各自的适用场景与陷阱。

```mermaid
flowchart TD
    A[评估指标] --> B{任务}
    B -->|分类| C[准确率 Accuracy]
    B -->|分类不平衡| D[Precision/Recall/F1<br/>PR-AUC]
    B -->|分类排序| E[ROC-AUC]
    B -->|回归| F[MSE/MAE/R²]
    B -->|检测/分割| G[IoU / mAP]
    B -->|语言模型| H[困惑度 / BLEU]
    C -.类别不平衡失真.-> D
```

## 分类指标

混淆矩阵是基础：TP（真正）、FP（假正）、FN（假负）、TN（真负）。

| 指标 | 公式 | 含义 |
|---|---|---|
| 准确率 Accuracy | $(TP+TN)/N$ | 整体正确率，**不平衡时失真** |
| 精确率 Precision | $TP/(TP+FP)$ | 预测为正中有多少真对 |
| 召回率 Recall | $TP/(TP+FN)$ | 真正中有多少被找出 |
| F1 | $\frac{2PR}{P+R}$ | P/R 调和平均，兼顾二者 |
| 特异度 | $TN/(TN+FP)$ | 真负中有多少被正确排除 |

**Precision-Recall 权衡**：阈值越高 Precision 越高、Recall 越低。PR 曲线下面积（PR-AUC/AP）适合不平衡场景。

**ROC-AUC**：ROC 曲线（TPR vs FPR，横轴假正率、纵轴真正率）下的面积，取值 0.5（随机）到 1（完美）。AUC 衡量"随机正样本排在随机负样本前面的概率"，对阈值不敏感、样本平衡时常用。**陷阱**：极度不平衡时 ROC-AUC 会过于乐观，此时看 PR-AUC 更可靠。

## 回归指标

- **MSE**：均方误差， penalize 大误差，可导。
- **MAE**：平均绝对误差，鲁棒。
- **RMSE**：MSE 平方根，量纲与目标一致。
- **$R^2$**：决定系数，$1-\frac{SS_{res}}{SS_{tot}}$，解释了多少方差，越接近 1 越好，可能为负。

## 检测与分割指标

**IoU**：预测框与真实框交并比（见 `cv-det`）。**mAP（mean Average Precision）**：每个类别的 AP（PR 曲线下面积）再对各类平均；COCO 用多 IoU 阈值（0.5:0.95）的 mAP。目标检测的核心指标。

## 语言模型指标

**困惑度（Perplexity）** $=e^{\text{交叉熵}}$，越低越好（见 `dl-rnn`）。**BLEU**：机器翻译的 n-gram 重叠度。**ROUGE**：摘要的召回式重叠。

## 类别不平衡的指标选择

准确率在不平衡时几乎无用（99% 负样本全预测为负也有 99%）。应选 **F1 / PR-AUC / 少数类召回**，配合重采样、类别权重、focal loss。看混淆矩阵而非单一数字。

## 面试追问链

- **Q：准确率为何在不平衡时失真？** → 全预测多数类也能得高准确率，掩盖少数类完全没学到。
- **Q：Precision 和 Recall 怎么权衡？** → 一个高另一个常低；按业务选（垃圾邮件要高精度、疾病筛查要高召回），F1 综合。
- **Q：F1 为什么用调和平均不用算术平均？** → 调和平均更惩罚两端悬殊（P 或 R 很低时 F1 明显下降）。
- **Q：ROC-AUC 和 PR-AUC 怎么选？** → 平衡数据看 ROC-AUC；极度不平衡看 PR-AUC（更关注少数类）。
- **Q：AUC 的直观含义？** → 随机正样本得分高于随机负样本的概率。
- **Q：mAP 怎么算？** → 每类的 PR 曲线下面积 AP，再对全部类别取平均。
- **Q：$R^2$ 能为负吗？** → 能，当模型比"预测均值"还差时为负。

## 推荐学习资源

- [scikit-learn 模型评估指南](https://scikit-learn.org/stable/model_selection.html)
- [Stanford CS229 课程资料](https://cs229.stanford.edu/)
- [COCO 检测评估标准](https://cocodataset.org/#detection-eval)

## 关联技能点

→ `cv-det`、`dl-rnn`、`ml-linear`、`ml-svm`、`ml-tree`、`ml-cluster`
