+++
description = "分支模型、rebase/merge、PR 流程与代码评审、submodule"
version = 1
updated = "2026-12-12"
math = false
+++

# Git

> **等级**：基础 ｜ **子领域**：工具使用 ｜ **技能 ID**：`git`

## 技能概述

分支模型、rebase/merge、PR 流程与代码评审、submodule

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| Learning/LLMs-Git | process_dataset.ipynb | IPYNB |
| Learning/LLMs-Git | pretrain.ipynb | IPYNB |
| AutoDrive/03-规划控制与预测 | L2 Vehicle Longitudinal Control.pdf | PDF |
| Learning/03-规划控制与预测 | L2 Vehicle Longitudinal Control.pdf | PDF |
| PnC_Codes/PythonRobotics-master | pull_request_template.md | MD |
| PnC_Codes/PythonRobotics-master | bug_report.md | MD |
| LLMs/llm-cookbook | 2. 模型、提示和解析器 Models, Prompts and Output Parsers.md | MD |
| LLMs/llm-cookbook | 6. 处理输入-链式 Prompt Chaining Prompts.md | MD |

## 学习路径

结合上表本地课程与论文实战，按「基础」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AI Basics/DeepLearning-master/11 实践方法论.pdf`（sha `d8dca8167ee7`）

实践⽅法论
朱明超
Email: deityrayleigh@gmail.com
Github: github.com/MingchaoZhu/DeepLearning
1 实践方法论
到⽬前为⽌，我们⼀直在谈论很多内容，涉及深度学习的理论⽅⾯。但是，理论与实际可⾏之间还存在很⼤差距。⼈们可能需要做出各种选择，包
括收集哪种类型的数据，在哪⾥找到该数据，是否应该收集更多数据，更改模型复杂性，更改 (添加/删除) 正则化，改进优化，调试软件实现等等。
建议的实⽤设计过程如下：
1. 确定⽬标，决定使⽤什么样的度量指标 (即⽤⼀个单⼀的数字指标来评估你的模型)——这代表了最终⽬标。这个度量指标的选择取决于该系
统旨在解决的问题。
2. 尽快建⽴端到端的工作流程，包括评估所需指标。也就是说，我们在设计⼀个系统时，要考虑 “数据”、“模型” 和 “分析” 三个模块的实现。要
尽快保证系统可以正确接受输⼊并预处理 (“数据” 模块)，系统可以以正确的格式⽣成输出 (“模型” 模块)，系统可以计算度量指标并可视化结
果 (“分析” 模块)。于是，我们最早在设计 “模型” 模块时，可以先⽤⼀个⾮常简单的模型。接下来，我们就可以只专注于改进 “模型” 模块中
的模型，然后就可以⽴即获得最终结果，并检查该改进是否优化了度量指标。
3. 很好地对系统进⾏检测，以确定性能瓶颈，这需要诊断哪些部分的性能比预期的差，并了解导致性能不佳的原因——过拟合、⽋拟合、建模问
题、数据问题、软件实现错误等等。
4. 根据上述诊断，可以通过添加更多数据、增加模型的容量、调整超参数或通过更好的标注来改善数据质量等等来不断地改进算法。
为此，本章讨论的内容包括如下：
• 性能度量指标
• 默认的基准模型
• 确定是否收集更多数据
• 选择超参数
• 调试策略
2 性能度量指标
如上所述，决定使⽤哪种错误指标⾮常重要，因为这最终将指导你如何取得进展。它应该⾜以代表你要实现的最终⽬标。例如，我们考虑⼀个
⼆分类问题–良/恶性乳腺癌肿瘤预测。现在，选择什么合理的指标来代表这⾥的最终⽬标呢？
2.1 错误率与准确性
⾸先考虑错误率 (Error rate) 和准确性 (Accuracy)。
• 错误率：分类错误的样本数占样本总数的⽐例 err。
• 准确性：分类正确的样本数占样本总数的⽐例 acc = 1 − err。
现在，我们考虑⼀种情况，如果我们有 1000 个样本，其中 995 个是良性的，只有 5 个⼈是恶性的。假设我们只关注预测的错误率与准确性，那么
如何设计好的模型？可以设计模型⽆论是什么样本输⼊，全部输出良性。此时的准确性是 99.5%，是不是很满意呢？但这种模型根本没有⽤。所以
说对于数据的类别存在不平衡的情况，不能只看错误率/准确性。
这便引出了查准率、查全率、ROC、AUC。
2.2 查准率、查全率与 F1 值
2.2.1 混淆矩阵
⾸先定义混淆矩阵 (Confusion matrix)：
Positive Prediction Negative Prediction
Positive Class TP FN
Negative Class FP TN
1
