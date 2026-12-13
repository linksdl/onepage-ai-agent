+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "场景生成"
skill_id = "scenario-gen"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 22:31"
version = 2
description = "驾驶场景合成、危险场景构造、世界图条件化重生成与回放验证。"
math = false
+++

# 场景生成

> **等级**：高阶 ｜ **子领域**：数据与仿真 ｜ **技能 ID**：`scenario-gen`

## 技能概述

场景生成把自动驾驶评测从"碰运气路测"变成可控实验：从真实日志挖掘高价值片段，用参数化扰动构造危险边界，用世界场景图描述道路、参与者、天气和光照条件，再在仿真中重生成与回放。目标不是生成好看的画面，而是稳定产出能暴露规划缺陷的长尾与 corner case。

主线：**真实片段挖掘 → 场景图抽象 → 参数扰动/对抗搜索 → 仿真回放 → 覆盖度与失败归因**。

```mermaid
flowchart TD
    A[真实驾驶日志] --> B[场景挖掘与标注]
    B --> C[世界场景图: 道路/参与者/天气]
    C --> D[参数化扰动]
    C --> E[对抗优化搜索]
    D --> F[仿真场景生成]
    E --> F
    F --> G[闭环回放评测]
    G --> H{是否暴露失败?}
    H -->|是| I[加入 corner case 回归集]
    H -->|否| J[扩展覆盖度继续生成]
```

## 核心机制

### 1. 场景表示

一个可生成场景至少包含：
- 静态道路结构：车道、路口、信号灯、限速。
- 动态参与者：位置、速度、意图、交互关系。
- 环境条件：天气、光照、时辰、路面附着。
- 自车初始状态与目标任务。
- 评测标准：成功、碰撞、越界、舒适性与规则违反。

世界场景图的价值是把这些要素结构化，便于条件化生成与组合泛化。

### 2. 生成方法

- **参数扰动**：改变车速、距离、遮挡、天气等连续参数。
- **组合生成**：在合法道路拓扑上组合参与者行为。
- **对抗搜索**：优化参与者轨迹，使被测策略失败。
- **生成模型**：学习真实场景分布，再采样稀有变体。
- **日志回放**：从真实数据重建，保证现实合理性。

### 3. 危险场景构造

常见危险模式：
- 前方车辆急刹、cut-in、鬼探头。
- 行人在遮挡区横穿。
- 信号灯冲突与不规则让行。
- 湿滑路面下制动距离变长。
- 传感器退化：雨雾、强光、遮挡。

风险场景应按严重度与发生概率分层，而不是只追求极端。

## 代码骨架：参数扰动生成

```python
def generate_variants(base_scene, sampler, n=100):
    scenes = []
    for _ in range(n):
        params = {
            "lead_ttc": sampler.uniform(0.6, 3.0),
            "occlusion": sampler.uniform(0.0, 0.8),
            "friction": sampler.uniform(0.3, 1.0),
            "light": sampler.choice(["day", "night", "glare"]),
        }
        scenes.append(base_scene.with_params(params))
    return scenes

def evaluate_scenes(scenes, simulator, planner):
    results = []
    for s in scenes:
        traj, metrics = simulator.closed_loop(s, planner)
        results.append((s, metrics, metrics["collision"]))
    return sorted(results, key=lambda x: x[2], reverse=True)
```

工程要点：
- 生成场景必须通过合法性检查，避免不可解场景污染评测。
- 场景版本、随机种子和资产版本必须可追踪。
- 失败样例要进入回归集，防止修好后复发。
- 闭环评测比开环轨迹误差更能暴露规划问题。

## 对比表

| 方法 | 覆盖性 | 现实性 | 可控性 |
|---|---:|---:|---:|
| 日志回放 | 中 | 高 | 低 |
| 参数扰动 | 中 | 中高 | 高 |
| 对抗生成 | 高 | 中 | 高 |
| 生成模型 | 高 | 取决于数据 | 中 |
| 手工设计 | 低 | 高 | 最高 |

## 面试追问链

- **Q：为什么需要危险场景生成？** → 真实路测中长尾事故太稀有，无法靠随机驾驶高效覆盖。
- **Q：场景图和普通参数列表有什么不同？** → 场景图显式表达实体关系与条件依赖，便于组合与泛化生成。
- **Q：开环生成和闭环评测区别？** → 开环只看预测/轨迹误差，闭环让自车行为影响场景演化，更能测出交互缺陷。
- **Q：如何避免生成不可解场景？** → 加入交通规则、动力学可行性和任务可达性约束。
- **Q：天气/光照重生成有什么价值？** → 检验感知在分布变化下的鲁棒性，而不只是规划能力。
- **Q：如何衡量场景集质量？** → 看覆盖率、难度分布、失败发现率、现实性与回归有效性。

## 推荐学习资源

- [CARLA 仿真器文档](https://carla.readthedocs.io/)
- [nuScenes 数据集](https://www.nuscenes.org/)
- [CommonRoad 场景基准](https://commonroad.in.tum.de/)
- [Apollo 开源平台](https://apollo.auto/)

## 关联技能点

→ `synthetic-data`、`data-loop`、`corner-case`、`embodied-data`、`carla`、`sim2real`

