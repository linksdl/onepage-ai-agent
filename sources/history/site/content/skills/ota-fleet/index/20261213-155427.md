+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "OTA"
skill_id = "ota-fleet"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "车队学习：影子模式、数据回流与挖掘、OTA 迭代闭环、数据闭环与持续部署，含流程、对比表、代码与面试追问链。"
math = false
+++

# ota-fleet

> **等级**：高阶 ｜ **子领域**：系统与工程 ｜ **技能 ID**：`ota-fleet`

## 技能概述

车队学习（Fleet Learning）让量产车队成为数据来源：车辆在真实道路运行，遇到罕见/困难场景时通过影子模式记录，回传到云端挖掘、标注、训练，再通过 OTA 推送更新到全车队。这是自动驾驶"数据飞轮"的核心——规模越大、数据越多、模型越好。

主线：**影子模式采集 → 数据回流 → 场景挖掘 → 训练迭代 → OTA 灰度发布 → 效果验证**。

```mermaid
flowchart TD
    A[量产车队运行] --> B[影子模式<br/>模型预测 vs 人类驾驶]
    B --> C{触发回传条件?<br/>接管/低置信/罕见}
    C -->|是| D[数据回流到云端]
    D --> E[场景挖掘/去重/标注]
    E --> F[训练+仿真验证]
    F --> G[OTA 灰度发布]
    G --> H[效果监控 → 全量推送]
    H --> A
```

## 影子模式

影子模式下模型"静默运行"但不控制车辆，人类驾驶为主。当模型预测与人类操作差异大（接管/disengagement）、或模型置信度低时，判定为有价值场景并触发回传。关键是触发策略——既要抓 corner case，又不能回传过多无效数据。

## 数据闭环

| 环节 | 内容 | 要点 |
|---|---|---|
| 采集 | 触发式回传 | 接管/异常/不确定性采样 |
| 挖掘 | 去重、场景聚类、价值打分 | 优先稀有/高危场景 |
| 标注 | 自动标注 + 人工校验 | 4D 标注、数据质检 |
| 训练 | 增量训练/重训 | 数据配比、课程 |
| 验证 | 仿真 + 封闭场地 | 回归测试防退化 |
| 发布 | OTA 灰度 | 分批推送、可回滚 |

## 代码：回传触发逻辑骨架

```python
def should_upload(pred, human_action, confidence, rarity):
    disagreement = action_distance(pred, human_action)
    if disagreement > DISAGREE_TH:
        return True, 'disengagement'
    if confidence < CONF_TH:
        return True, 'low_confidence'
    if rarity > RARITY_TH:
        return True, 'rare_scene'
    return False, None
```

## 面试追问链

- **Q：什么是影子模式？** → 模型后台运行但不控制车辆，与人类驾驶对比，差异大时记录场景，安全采集 corner case。
- **Q：为什么需要数据闭环？** → 真实场景无穷无尽，一次性训练无法覆盖；闭环让车队规模转化为持续的模型提升。
- **Q：数据回传如何控制成本？** → 触发式采集、边缘预处理、去重压缩、价值打分优先高价值数据。
- **Q：OTA 为什么要灰度发布？** → 先小范围验证效果与安全性，防止问题版本全量推送；出问题可快速回滚。
- **Q：如何防止新模型退化？** → 回归测试集 + 仿真批量验证 + 影子模式对比，确保旧场景不掉点才发布。

## 推荐学习资源

- [Tesla AI Day：数据闭环](https://www.youtube.com/watch?v=j0z4FweCy4M)
- [自动驾驶数据闭环综述](https://arxiv.org/search/?query=autonomous+driving+data+closed+loop&searchtype=all)
- [MLOps 持续部署实践](https://mlops-guide.ai/)

## 关联技能点

→ `data-pipeline`、`model-monitor`、`eval-protocol`、`auto-labeling`、`simd`、`scenario-gen`

