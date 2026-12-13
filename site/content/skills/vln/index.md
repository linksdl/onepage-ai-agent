+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "VLN"
skill_id = "vln"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "视觉语言导航：指令-路径对齐、R2R/REVERIE、地图记忆与前瞻探索。"
math = false
+++

# VLN

> **等级**：高阶 ｜ **子领域**：模型与学习范式 ｜ **技能 ID**：`vln`

## 技能概述

VLN（Vision-Language Navigation）要求智能体根据自然语言指令在未知环境中导航，例如"走到厨房门口的桌子旁"。它连接语言 grounding、视觉感知、空间记忆和动作规划：模型既要理解指令中的物体/方向/顺序，又要把这些语义对齐到当前观察和可走路径。R2R、REVERIE 等基准分别强调路径跟随与远程目标定位。

主线：**语言指令解析 → 视觉观察编码 → 指令-路径对齐 → 地图记忆 → 前瞻探索与执行**。

```mermaid
flowchart TD
    A[语言指令] --> B[指令编码与子目标拆分]
    C[RGB/深度观察] --> D[视觉/空间特征]
    B --> E[跨模态对齐]
    D --> E
    E --> F[地图记忆/拓扑图]
    F --> G[候选方向评分]
    G --> H[前瞻模拟/探索]
    H --> I[动作执行]
    I --> C
```

## 核心机制

### 1. 任务形态

- R2R：按详细路径指令走到目标视点。
- REVERIE：从高层目标描述找到远处物体。
- VLN-CE：连续环境中导航，动作更接近真实机器人。
- Room-to-Room / ObjectNav：目标粒度不同。

### 2. 指令-路径对齐

模型需要把语言片段对齐到时间步或视点：
- "左转后经过第二个门"对应路径阶段。
- 方向词需要转换到当前朝向坐标系。
- 物体名词需要 grounding 到观察或地图节点。

常用监督包括路径-指令匹配损失、进度预测和对比学习。

### 3. 地图记忆

- 拓扑图：节点是视点，边是可走连接。
- 语义地图：节点带物体/房间标签。
- 度量地图：带真实几何坐标。
- 记忆更新： visited、已探索、目标候选概率。

### 4. 前瞻探索

在没有明确目标位置时，需要评估候选方向的未来收益：
- 看一步/多步后的观察。
- 估计目标出现概率。
- 平衡探索新区域与回到语言提示区域。
- 避免循环和重复访问。

## 代码骨架

```python
def vln_step(obs, instruction, memory, encoder, planner):
    lang = encoder.encode_instruction(instruction)
    vis = encoder.encode_observation(obs)
    memory.update(vis, pose=obs.pose)

    candidates = memory.neighbor_nodes(obs.current_node)
    scores = [planner.score(node, lang, memory) for node in candidates]
    target = candidates[int(np.argmax(scores))]

    if memory.visited_loop(target):
        target = planner.explore_unvisited(memory)
    return target.action
```

工程要点：
- 指令和动作坐标系必须统一。
- 低层避障与高层导航决策要分层。
- 断线/回环是常见失败，需显式惩罚重复访问。
- 从仿真到真机要处理视觉差异和定位误差。

## 对比表

| 方法 | 记忆 | 优点 | 局限 |
|---|---|---|---|
| 序列决策 | 隐式 | 简单 | 易忘历史 |
| 拓扑图 VLN | 显式节点 | 可解释 | 依赖视点图 |
| 语义地图 | 物体/房间 | 适合高层指令 | 构建误差 |
| 端到端多模态 | 隐式/混合 | 表达强 | 数据需求高 |

## 面试追问链

- **Q：VLN 与普通导航的区别？** → VLN 必须把语言语义与空间路径对齐，不只是找最短路径。
- **Q：R2R 和 REVERIE 有什么不同？** → R2R 指令更细、路径明确；REVERIE 目标更抽象、需要远程物体定位。
- **Q：为什么需要地图记忆？** → 指令常引用过去/远处信息，单帧观察不足。
- **Q：前瞻探索如何避免循环？** → 维护 visited 状态并对重复节点惩罚。
- **Q：方向词如何落地？** → 必须转换到当前 agent 朝向坐标系。
- **Q：VLN 到真机的最大差距？** → 视觉分布、定位误差和连续动作控制。

## 推荐学习资源

- [Vision-and-Language Navigation: A Survey](https://arxiv.org/abs/2004.05124)
- [R2R: Learning to Navigate the Space Around You](https://arxiv.org/abs/1711.09657)
- [REVERIE: Remote Embodied Visual Referring Expression in Real Indoor Environments](https://arxiv.org/abs/1807.08129)
- [VLN-CE: Vision-and-Language Navigation in Continuous Environments](https://arxiv.org/abs/2008.02729)

## 关联技能点

→ `vlm`、`planning`、`path-planning`、`slam`、`spatial-reason`、`world-model`

