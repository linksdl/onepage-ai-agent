+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "MuJoCo"
skill_id = "mujoco"
level = "基础"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "MuJoCo：MJCF 建模、接触精度与软接触、MJX 并行仿真、DM Control/RoboSuite/robomimic/MetaWorld 基准，含建模要点、对比表与面试追问链。"
math = false
+++

# mujoco

> **等级**：基础 ｜ **子领域**：仿真平台 ｜ **技能 ID**：`mujoco`

## 技能概述

MuJoCo（Multi-Joint dynamics with Contact）是机器人/强化学习常用的物理仿真引擎，以接触动力学精度高、速度快著称。核心是 MJCF（XML）建模——描述机器人连杆、关节、执行器、接触参数；MJX 是其在 JAX 上的可微并行版本，能在 GPU 上大规模并行仿真，成为 RL 训练的重要基础设施。

```mermaid
flowchart TD
    A[MJCF 模型<br/>body/joint/actuator/contact] --> B[MuJoCo 引擎<br/>约束求解 + 软接触]
    B --> C[仿真: 动力学 + 传感]
    C --> D[MJX: JAX 并行可微]
    D --> E[大规模 RL 训练]
    C --> F[基准: DM Control/RoboSuite/MetaWorld]
    F --> G[算法评测与对比]
```

## MJCF 建模要点

- **body 树**：定义连杆层级、惯性、几何（geom）。
- **joint**：关节类型（hinge/slide/ball/free）、范围、阻尼。
- **actuator**：电机/力矩/位置控制，增益与力限。
- **contact**：接触对、摩擦、软接触参数（solimp/solref），影响仿真稳定性与真实性。

## 引擎与基准

| 特性 | MuJoCo | MJX |
|---|---|---|
| 实现 | C++ | JAX |
| 并行 | CPU 单线程 | GPU 大规模并行 |
| 可微 | 有限 | 原生可微 |
| 适用 | 单/少量仿真、精度验证 | RL 大规模训练 |

常见基准：**DM Control**（连续控制经典）、**RoboSuite**（机器人操作）、**robomimic**（模仿学习）、**MetaWorld**（多任务机械臂）。

## 代码：MJCF 最小模型与仿真骨架

```xml
<mujoco>
  <worldbody>
    <body name="ball" pos="0 0 1">
      <freejoint/>
      <geom type="sphere" size="0.1"/>
    </body>
    <geom name="floor" type="plane" size="2 2 0.1" pos="0 0 0"/>
  </worldbody>
</mujoco>
```

```python
import mujoco
model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)
for _ in range(1000):
    mujoco.mj_step(model, data)   # 推进仿真
```

## 面试追问链

- **Q：MuJoCo 相对其他仿真器的优势？** → 接触动力学精度高、仿真快、MJCF 建模灵活，是连续控制 RL 的事实标准之一。
- **Q：MJX 的意义？** → 用 JAX 实现可微 + GPU 并行，能大规模并行仿真，极大加速 RL 训练（类似 Isaac Gym）。
- **Q：软接触参数为什么重要？** → solimp/solref 控制接触柔顺度与约束求解，直接影响仿真稳定性与 Sim2Real 迁移效果。
- **Q：DM Control/RoboSuite 等基准的区别？** → DM Control 偏经典连续控制（人形/猎豹），RoboSuite 偏机器人操作，MetaWorld 偏多任务，robomimic 偏模仿学习。
- **Q：Sim2Real 里 MuJoCo 的局限？** → 接触/摩擦模型仍是近似，柔性物体/复杂传感器仿真能力有限，需域随机化弥补 gap。

## 推荐学习资源

- [MuJoCo 官方文档](https://mujoco.readthedocs.io/)
- [MJX 文档](https://mujoco.readthedocs.io/en/latest/mjx.html)
- [DM Control Suite](https://github.com/deepmind/dm_control)

## 关联技能点

→ `isaac`、`gazebo`、`sapien`、`domain-rand`、`sim2real`、`sysid`

