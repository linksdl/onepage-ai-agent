+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "具身评测基准"
skill_id = "bench-embodied"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 22:32"
version = 4
description = "具身评测基准：LIBERO/CALVIN/RoboCasa 与真机长程任务、仿真与真机评测的差异与指标，含对比表与面试追问链。"
math = false
+++

# 具身评测基准

> **等级**：进阶 ｜ **子领域**：评测与安全 ｜ **技能 ID**：`bench-embodied`

## 技能概述

具身智能的进展需要**标准化、可复现的评测基准**来横向比较方法。仿真基准（LIBERO、CALVIN、RoboCasa 等）提供大规模、可控、低成本的机械臂操作任务，真机评测则验证 sim2real 与真实长程可靠性。核心问题是：不同基准的任务长度、语言条件、泛化要求差异大，**单一分数不能代表综合能力**；而且仿真高分未必迁移真机。理解各基准特性与评测协议，是设计实验与解读论文结果的基础（见 `bench-embodied`、`simd`）。

主线：**仿真基准（LIBERO/CALVIN/RoboCasa）→ 任务与指标 → 真机长程评测 → sim2real gap**。

```mermaid
flowchart TD
    A[具身模型/策略] --> B[仿真基准]
    B --> B1[LIBERO 多任务操作]
    B --> B2[CALVIN 长程语言条件]
    B --> B3[RoboCasa 家庭场景]
    A --> C[真机评测<br/>长程成功率/泛化]
    B --> D[成功率/序列完成率]
    C --> D
    D --> E[sim2real gap 分析]
```

## 主流基准对比

| 基准 | 场景 | 特点 | 指标 |
| --- | --- | --- | --- |
| LIBERO | 桌面多任务 | 分空间/物体/目标/4 类套件，测 lifelong 多任务与泛化 | 任务成功率 |
| CALVIN | 桌面长程 | 语言条件，4 个任务串联连续执行 | 序列完成率（连续完成数） |
| RoboCasa | 家庭场景（基于 ManiSkill3/OmniGibson） | 大规模、多样化家庭操作任务 | 成功率 |
| BEHAVIOR / Ravens | 家庭/桌面 | 长程活动、铰接物体 | 子目标完成率 |
| Open X-Embodiment | 跨本体数据 | 多机器人数据集与评测 | 跨本体泛化 |

**LIBERO** 强调多任务与知识迁移（含四个逐步加难的 suite）；**CALVIN** 强调长程语言条件序列（连续完成多个子任务，指标是平均连续完成步数）；**RoboCasa** 提供大规模家庭场景与日常任务，测泛化。

## 评测指标

- **任务成功率**：完成单个任务的比例（最常见）；
- **序列完成率 / 长度**：连续完成多个子任务的数量（CALVIN 的核心指标，更能反映长程可靠性）；
- **泛化维度**：见过的物体/新物体、新场景、新指令、跨本体（不同机器人）；
- **效率**：完成任务的时间/步数、是否依赖大量重试；
- **真机**：长程任务成功率、跨本体泛化、鲁棒性（光照/摆放变化）。

## 仿真 vs 真机

| 维度 | 仿真 | 真机 |
| --- | --- | --- |
| 规模/成本 | 大规模、便宜、可并行 | 昂贵、慢 |
| 可控性 | 高（可复现、可随机化） | 低（环境多变） |
| 保真度 | 有 gap（接触/摩擦/视觉） | 真实 |
| 适用 | 快速迭代、预训练、域随机化 | 最终验证 sim2real |

**sim2real gap**：仿真中接触动力学、摩擦、传感器噪声、光照纹理与真实有差异，仿真高分不保证真机可用。用域随机化（见 `domain-rand`）、高保真仿真（`simd`）、真机数据微调缓解。

## 评测陷阱

- **过拟合基准**：针对特定基准调参，泛化到新任务差；
- **协议不统一**：不同的初始分布、语言模板、成功判定导致分数不可比（见 `bench-embodied`）；
- **长程 vs 单步**：单步成功率高不代表长程序列可靠（误差累积，见 `agent-eval` 的过程指标）；
- **成功率之外的质量**：是否柔顺、是否安全、是否依赖不现实的复位。

## 面试追问链

1. **Q**：为什么具身评测既需要仿真又需要真机？
   **A**：仿真大规模、可控、便宜，适合快速迭代与预训练；真机验证 sim2real 与真实长程可靠性。二者互补——仿真提供规模，真机提供可信度。
2. **Q**：CALVIN 的"序列完成率"为什么比单任务成功率更能反映能力？
   **A**：单任务成功率高不代表能连续完成多个任务（误差会累积）。序列完成率要求连续执行多个语言条件子任务，更贴近真实长程操作可靠性。
3. **Q**：什么是 sim2real gap，如何缓解？
   **A**：仿真与真实在接触动力学、摩擦、视觉纹理、传感噪声上的差异导致仿真策略迁移下降。缓解：域随机化、高保真仿真、真机数据微调、在线适配。
4. **Q**：解读具身论文分数时要注意什么？
   **A**：看评测协议是否一致（初始分布、语言模板、成功判定）、泛化维度（新物体/场景/本体）、是单步还是长程、是否只过拟合基准；单一分数不能代表综合能力。

## 推荐学习资源

- [LIBERO 基准](https://libero-project.github.io/)
- [CALVIN 基准](https://github.com/mees/calvin)
- [RoboCasa 项目](https://robocasa.ai/)
- [Open X-Embodiment (arXiv:2310.08864)](https://arxiv.org/abs/2310.08864)

## 关联技能点

→ `simd`、`domain-rand`、`bench-embodied`、`agent-eval`、`il`、`artic-obj`

<!-- merge:bench-embodied -->

## 并入：评测协议设计

### 技能概述

一个模型的"分数"只有在**明确、可复现、低方差**的评测协议下才有意义。评测协议设计要解决：用什么数据（划分与去重）、用什么指标（任务对齐）、如何保证公平可复现（固定种子、版本锁定）、结果是否可信（方差、置信区间、显著性检验）。大模型时代还要处理**数据污染**（训练集混入了测试题）和**评判者偏差**（LLM-as-judge 的位置/长度偏好）。糟糕的评测会系统性地误导迭代方向——比模型本身的问题更危险。

主线：**明确任务与指标 → 数据划分防泄漏 → 控制随机性 → 统计置信 → 报告可复现**。

```mermaid
flowchart TD
    A[定义任务目标] --> B[选择对齐指标<br/>准确率/F1/BLEU/人类偏好]
    B --> C[数据划分<br/>train/val/test 去重叠]
    C --> D[防泄漏<br/>去重/时间切分/污染检测]
    D --> E[控制随机性<br/>固定seed/版本锁定]
    E --> F[多seed重复<br/>均值±方差/置信区间]
    F --> G[显著性检验]
    G --> H[结构化报告<br/>配置+数据+代码版本]
```

### 数据集划分与防泄漏

- **三段划分**：train 训练、val 调参选模型、test 只最终评一次。反复用 test 调参等于"用测试集训练"，导致过拟合测试集；
- **去重与近重复**：训练集与测试集间做 n-gram / MinHash 去重，避免记忆导致虚高；
- **时间切分**：时序数据（用户行为、日志）按时间切分更贴近真实分布，随机切分会造成未来信息泄漏；
- ** contamination 检测**：LLM 评测要检查测试题是否出现在训练语料（如 GSM1k 之于 GSM8K），可用 n-gram 重叠、模型成员推断；
- **分组切分**：同源样本（同一用户/同一张图的增强）必须落在同一划分，否则信息跨越。

### 指标选择

| 任务 | 常用指标 | 陷阱 |
| --- | --- | --- |
| 分类 | Accuracy、Precision/Recall、F1、AUC | 类别不平衡时 Accuracy 失真，看 PR-AUC |
| 检测 | mAP、IoU、NDS | 阈值与评估范围必须固定（见 `ad-percep-lib`） |
| 生成 | BLEU/ROUGE、CIDEr | 与人类相关性弱，需补人工评测 |
| LLM 问答 | pass@k、准确率、Elo、胜率 | 位置偏差、长度偏差、评判者偏好 |
| 排序/检索 | NDCG、MRR、Recall@k | k 的取值影响结论 |

指标必须**与业务目标对齐**。生成任务尤其要搭配人工评测或 LLM-as-judge，并对 judge 做位置交换（消除位置偏好）、长度控制等校准。

### 控制随机性与可复现

- **固定随机种子**：Python / NumPy / PyTorch / CUDA 全部设 seed，开启 deterministic 算法（可能牺牲速度）；
- **版本锁定**：记录数据版本、代码 commit、模型权重 hash、依赖版本、超参配置；
- **多 seed 重复**：报告"均值 ± 标准差"而非单次最好值；小数据集用 bootstrap 估计置信区间；
- **显著性检验**：两个模型的差异用配对 t 检验 / Wilcoxon / bootstrap，避免"差 0.3 个点就宣称 SOTA"的误判；
- **A/B 在线评测**：线上流量实验要算样本量与功效（power），避免过早下结论。

### 可复现报告模板

一次评测至少记录：任务定义、数据版本与划分规则、预处理、模型权重标识、全部超参、随机种子、硬件与依赖、指标实现版本、原始逐样本结果（便于复核）。用 `dvc` / W&B / MLflow 追踪实验（见 `mlops`、`observability`）。

### 面试追问链

1. **Q**：为什么不能反复在 test 集上调参？
   **A**：每次根据 test 结果改模型，等于把 test 信息泄漏进决策过程，最终 test 分数不再是无偏估计，泛化到真实数据会掉点。应只用 val 调参，test 最后一次性评估。
2. **Q**：LLM-as-judge 有哪些偏差，如何缓解？
   **A**：位置偏差（偏好靠前答案）、长度偏差（偏好更长）、自我增强偏差（偏好同模型输出）。缓解：交换答案位置取平均、控制长度、用更强/多评委、与人工标注对齐校准。
3. **Q**：两个模型准确率差 1 个百分点，能说更好吗？
   **A**：不能。要做显著性检验（配对检验/bootstrap 置信区间），看差异是否超过随机波动，尤其样本量小的时候。
4. **Q**：如何检测 benchmark 数据污染？
   **A**：用 n-gram/嵌入相似度找训练语料与测试题重叠、构造"新题"（如 GSM1k）看模型是否依然高分、做成员推断。

### 推荐学习资源

- [Hugging Face Evaluate](https://huggingface.co/docs/evaluate/)
- [Open LLM Leaderboard](https://huggingface.co/spaces/open-llm-leaderboard/open_llm_leaderboard)
- [HELM 评测框架](https://crfm.stanford.edu/helm/)
- [EleutherAI lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)

### 关联技能点

→ `llm-system`、`observability`、`mlops`、`embodied-data`、`ad-percep-lib`、`rl-agent`

<!-- merge:bench-embodied -->

## 并入：bench-embodied

### 技能概述

世界模型/视频生成模型"看起来真实"不等于"懂物理"。物理理解评测专门检验模型是否学到物理规律：物体是否遵循重力、碰撞、守恒，是否理解因果与反事实。Physics-IQ 等基准通过对比生成视频与真实物理过程的吻合度打分，是评估世界模型物理保真度的关键。

```mermaid
flowchart TD
    A[初始场景 + 动作] --> B[世界模型生成未来]
    A --> C[真实物理模拟/视频]
    B --> D[对比: 物体轨迹/碰撞/状态]
    C --> D
    D --> E[物理一致性得分]
    E --> F[反事实测试: 改变条件看预测]
    F --> G[因果理解评估]
```

### 评测维度

| 维度 | 检验内容 | 方法 |
|---|---|---|
| 常识一致 | 重力/支撑/碰撞是否合理 | 生成视频 vs 真实对比 |
| 守恒律 | 动量/能量是否守恒 | 轨迹物理量统计 |
| 反事实 | 改变初始条件预测是否正确 | 干预实验 |
| 因果 | 是否理解因果而非相关 | 因果基准 |

### Physics-IQ 类基准

给模型看物理场景初始状态，让它预测后续演化，与真实物理视频/模拟对比。指标包括帧级相似度、物体轨迹误差、事件检测（碰撞/落地时刻）。关键是区分"视觉像"和"物理对"——画面清晰但物体违反重力依然得低分。

### 代码：物理一致性评估骨架

```python
def physics_consistency_score(pred_frames, real_frames, detector):
    visual = lpips(pred_frames, real_frames).mean()
    pred_traj = detector.track(pred_frames)
    real_traj = detector.track(real_frames)
    traj_err = trajectory_mse(pred_traj, real_traj)
    event_err = event_timing_diff(pred_frames, real_frames)
    return {'visual': visual, 'traj': traj_err, 'event': event_err}
```

### 面试追问链

- **Q：为什么要专门评测物理理解？** → 视觉真实感指标（FID/清晰度）无法反映模型是否遵守物理规律；世界模型价值在于正确预测物理世界。
- **Q：反事实测试为什么重要？** → 检验模型是否学到因果机制而非表面相关；改变条件后正确预测才说明真懂。
- **Q：如何区分"看起来真"和"物理对"？** → 对比物体轨迹、碰撞时刻、守恒量等物理量，而不只看像素相似度。
- **Q：物理评测的难点？** → 真实物理真值难获取、生成随机性大、速度/力等细粒度量难从视频估计。
- **Q：物理保真度和下游任务的关系？** → 高保真世界模型能作为仿真器训练策略、做规划，物理错误会误导下游决策。

### 推荐学习资源

- [Physics-IQ 基准](https://arxiv.org/search/?query=Physics-IQ+benchmark&searchtype=all)
- [World Model 评测综述](https://arxiv.org/search/?query=world+model+evaluation+physical&searchtype=all)
- [视频生成物理一致性研究](https://arxiv.org/search/?query=video+generation+physics+consistency&searchtype=all)

### 关联技能点

→ `wfm`、`world-model`、`bench-embodied`、`video-tokenizer`、`video-curation`、`world-model`
