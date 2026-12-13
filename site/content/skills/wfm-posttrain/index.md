+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "WFM 下游定制"
skill_id = "wfm-posttrain"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "世界基座模型下游定制：从通用 WFM 微调到场景/本体/任务专用世界模型。"
math = false
+++

# WFM 下游定制

> **等级**：高阶 ｜ **子领域**：世界基座模型 ｜ **技能 ID**：`wfm-posttrain`

## 技能概述

世界基座模型具备通用物理动态先验，但落到具体机器人、场景和任务时仍需后训练：把通用"会生成合理未来"的能力，收窄为对特定本体动作、接触规律和任务目标可靠的世界模型。Post-trained WFM 的价值在于用较小数据成本获得专用预测器、仿真器或策略训练环境，而不是从零训练一个世界模型。

主线：**通用 WFM → 场景/本体数据收集 → 条件化微调 → 物理一致性校正 → 下游验证**。

```mermaid
flowchart TD
    A[通用世界基座模型] --> B[下游数据: 场景/动作/任务]
    B --> C[条件化微调]
    C --> D[物理一致性校正]
    D --> E{专用 WFM}
    E --> F1[策略训练环境]
    E --> F2[预测与规划]
    E --> F3[合成数据生成]
    F1 --> G[真机/仿真验证]
    F2 --> G
    F3 --> G
```

## 核心机制

### 1. 为什么要后训练

- 通用 WFM 见过大量视频，但未必懂特定夹爪、轮胎或人形关节。
- 任务关心的物理细节不同：抓取看接触，驾驶看交互，人形看平衡。
- 通用生成目标偏好视觉真实，下游需要动作条件和状态一致性。

### 2. 微调数据

需要覆盖：
- 目标本体动作与状态轨迹。
- 场景中的物体、材质、光照和布局。
- 成功/失败样本，尤其接触与恢复片段。
- 统一的动作、相机和时间戳定义。

数据规模不必与预训练同量级，但必须命中下游分布。

### 3. 微调策略

- 全量微调：表达力强但成本高、易灾难遗忘。
- LoRA/Adapter：低成本注入场景/本体适配。
- 条件 token：显式加入 robot id、task id、scene id。
- 多目标：扩散重建 + 动作一致性 + 短程状态预测。
- 课程：先静态场景，再动态交互和接触。

### 4. 验证

- 预测误差：短程/长程状态误差。
- 动作条件响应：不同动作是否产生合理未来差异。
- 物理一致性：接触、物体恒存、稳定性。
- 下游收益：策略在真实或高保真仿真中的成功率。

## 代码骨架

```python
def posttrain_wfm(base_wfm, data, adapter="lora"):
    model = attach_adapter(base_wfm, adapter)
    for batch in data:
        cond = build_condition(batch.obs, batch.action, batch.task_id)
        loss = model.diffusion_loss(batch.future, cond=cond)
        loss += physics_consistency_loss(model, batch)
        loss.backward()
        optimizer.step()
    return model
```

工程要点：
- 后训练数据必须保持动作/状态/时间戳严格一致。
- Adapter 版本要和本体/场景版本绑定。
- 长程 rollout 漂移要单独评测。
- 后训练模型输出到控制链路前仍需安全过滤。

## 对比表

| 策略 | 成本 | 适配强度 | 风险 |
|---|---:|---:|---|
| Prompt/条件工程 | 低 | 低 | 难改物理规律 |
| LoRA/Adapter | 中 | 中高 | 需管理多适配器 |
| 部分微调 | 高 | 高 | 遗忘通用能力 |
| 全量微调 | 最高 | 最高 | 成本与过拟合 |

## 面试追问链

- **Q：通用 WFM 为什么不直接可用？** → 它缺乏特定本体动作和场景接触规律的校准。
- **Q：LoRA 为什么适合 WFM 下游定制？** → 以较低成本注入领域适配，同时保留基座能力。
- **Q：如何避免灾难遗忘？** → 混少量通用数据、冻结主干、使用正则和早停。
- **Q：后训练数据需要失败样本吗？** → 需要，尤其恢复和临界接触场景。
- **Q：如何判断后训练成功？** → 看短/长程预测误差和下游策略成功率，而不只看视频质量。
- **Q：WFM 输出能直接控制机器人吗？** → 不能，应作为预测/规划辅助，最终动作经控制器与安全层。

## 推荐学习资源

- [NVIDIA Cosmos 论文 (arXiv:2402.17177)](https://arxiv.org/abs/2402.17177)
- [World Models (arXiv:1803.10122)](https://arxiv.org/abs/1803.10122)
- [Genie: Generative Interactive Environments (arXiv:2402.15319)](https://arxiv.org/abs/2402.15319)
- [LoRA (arXiv:2106.09685)](https://arxiv.org/abs/2106.09685)

## 关联技能点

→ `wfm`、`wfm-native-pretrain`、`cosmos`、`world-model`、`sft-data`、`synthetic-data`

